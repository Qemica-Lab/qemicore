//! Generalised second-order perturbation theory with the full resonance
//! treatment: Fermi and Darling–Dennison polyads, intensity-oriented tests and
//! second-order couplings.
//!
//! # What [`super::gvpt2`] has, and what this adds
//!
//! [`super::gvpt2`] treats Fermi resonances `ω_i + ω_j ≈ ω_k` found by a
//! detuning window and the two-level (Martin) test. That remains the default
//! everywhere. This module runs the same deperturbed constants and the same
//! polyad construction, with four opt-in additions, each a setting:
//!
//! 1. **A coefficient test for Fermi resonances**
//!    ([`Settings::fermi_coefficient`]). Energy tests miss resonances that
//!    matter for intensities, because a resonance can mix two states strongly
//!    while shifting their energies little. Yang and Bloino therefore test the
//!    magnitude of the first-order wavefunction coefficient as well; here that
//!    coefficient is `|W/Δ|`, the amplitude the coupling `W` mixes into a state
//!    across the gap `Δ`. A candidate inside the window is treated when either
//!    test passes, which is how their resonance list is built.
//! 2. **Darling–Dennison resonances** ([`Settings::darling_dennison`]). Two
//!    near-degenerate modes `ω_i ≈ ω_j` couple the fundamentals `|1_i⟩` and
//!    `|1_j⟩` (1–1) and the overtones `|2_i⟩` and `|2_j⟩` (2–2) through the
//!    quartic constants at first order and the cubic constants at second. No
//!    second-order *energy* has a denominator `ω_i − ω_j` — the cubic terms
//!    cannot connect the two states in one step — so nothing is removed from
//!    the anharmonic constants; the coupling is added to the polyad matrix and
//!    the levels re-diagonalised. Detection follows the defaults of Yang,
//!    Mendolicchio, Barone and Bloino: detuning below 100 cm⁻¹ and coupling at
//!    least 10 cm⁻¹ for both kinds, with the optional intensity-oriented
//!    weighted test `|K|/Δ²` and coefficient test `|K/Δ|` for 1–1.
//! 3. **The coupling element** is the second-order effective-Hamiltonian
//!    (Van Vleck) element between the two states,
//!
//!    ```text
//!    K_ab = ⟨a|V₄|b⟩ + ½ Σ_{k ∉ P} ⟨a|V₃|k⟩⟨k|V₃|b⟩ [1/(E_a − E_k) + 1/(E_b − E_k)]
//!    ```
//!
//!    evaluated as a sum over states by `super::sparse::van_vleck` rather
//!    than as a closed form: the same function gives the 1–1 coupling between
//!    any pair of levels (fundamentals, hot bands) and the 2–2 one, and the
//!    states of the polyad `P` are excluded so that a treated Fermi partner is
//!    not counted twice.
//! 4. **Second-order couplings throughout the polyad**
//!    ([`Settings::second_order_couplings`]). With it, every pair of polyad
//!    states not joined by a treated first-order (Fermi) coupling receives
//!    its Van Vleck element, the large-effective-Hamiltonian treatment of
//!    VPT2+K. Without it only treated couplings are present, as in
//!    [`super::gvpt2`].
//!
//! With every addition off the result is [`super::gvpt2`]'s, bit for bit:
//! [`run`] delegates the levels to it.
//!
//! # What is not here
//!
//! The 2–11 and 11–11 Darling–Dennison classes (`|2_i⟩` with `|1_k 1_l⟩`, and
//! `|1_i 1_j⟩` with `|1_k 1_l⟩`) are not detected; a second-order coupling
//! between such states enters only through [`Settings::second_order_couplings`]
//! when both are already in one polyad. Degenerate modes are refused, as in
//! [`super::gvpt2`]: the non-Abelian formulation needs the vibrational angular
//! momentum constants this family does not compute.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use super::force_field::QuarticForceField;
use super::gvpt2::{self, Candidate, Treatment};
use super::sparse::{self, Config, Potential};
use super::vpt2;
use super::{OmittedTerm, eigh_scaled, invalid, numeric, unsupported};

/// Default largest `|ω_i − ω_j|` of a 1–1 Darling–Dennison candidate, cm⁻¹.
pub const DEFAULT_DD11_MAX_DETUNING: f64 = 100.0;

/// Default smallest `|K|` of a treated 1–1 candidate, cm⁻¹.
pub const DEFAULT_DD11_MIN_COUPLING: f64 = 10.0;

/// Default largest `|2ω_i − 2ω_j|` of a 2–2 Darling–Dennison candidate, cm⁻¹.
pub const DEFAULT_DD22_MAX_DETUNING: f64 = 100.0;

/// Default smallest `|K|` of a treated 2–2 candidate, cm⁻¹.
pub const DEFAULT_DD22_MIN_COUPLING: f64 = 10.0;

/// The coefficient threshold [`Settings::literature`] uses for the Fermi
/// coefficient test: Yang and Bloino recommend 0.1–0.5 and call 0.4–0.5 the
/// more robust end.
pub const DEFAULT_COEFFICIENT_THRESHOLD: f64 = 0.4;

/// Detection of Darling–Dennison resonances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DarlingDennison {
    /// Largest `|ω_i − ω_j|`, cm⁻¹, of a 1–1 candidate.
    pub max_detuning_11: f64,
    /// Smallest `|K|`, cm⁻¹, of a treated 1–1 candidate.
    pub min_coupling_11: f64,
    /// Optional intensity test: a 1–1 candidate is also treated when
    /// `|K|/Δ²`, in cm, reaches this.
    pub min_weighted_11: Option<f64>,
    /// Optional coefficient test: a 1–1 candidate is also treated when
    /// `|K/Δ|` reaches this.
    pub coefficient_11: Option<f64>,
    /// Largest `|2ω_i − 2ω_j|`, cm⁻¹, of a 2–2 candidate.
    pub max_detuning_22: f64,
    /// Smallest `|K|`, cm⁻¹, of a treated 2–2 candidate.
    pub min_coupling_22: f64,
}

impl Default for DarlingDennison {
    fn default() -> Self {
        Self {
            max_detuning_11: DEFAULT_DD11_MAX_DETUNING,
            min_coupling_11: DEFAULT_DD11_MIN_COUPLING,
            min_weighted_11: None,
            coefficient_11: None,
            max_detuning_22: DEFAULT_DD22_MAX_DETUNING,
            min_coupling_22: DEFAULT_DD22_MIN_COUPLING,
        }
    }
}

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The Fermi window, two-level threshold and treatment of
    /// [`super::gvpt2`]; the treatment applies to every resonance class.
    pub fermi: gvpt2::Settings,
    /// Treat a Fermi candidate whose `|W/Δ|` reaches this, in addition to
    /// those passing the two-level test. Off by default.
    pub fermi_coefficient: Option<f64>,
    /// Detect and treat Darling–Dennison resonances. Off by default.
    pub darling_dennison: Option<DarlingDennison>,
    /// Couple every pair of polyad states at second order. Off by default.
    pub second_order_couplings: bool,
}

#[allow(
    clippy::derivable_impls,
    reason = "the defaults are spelled out where the method card reads them"
)]
impl Default for Settings {
    fn default() -> Self {
        Self {
            fermi: gvpt2::Settings::default(),
            fermi_coefficient: None,
            darling_dennison: None,
            second_order_couplings: false,
        }
    }
}

impl Settings {
    /// The protocol of Yang and Bloino with the benchmark defaults of Yang et
    /// al.: Fermi window 200 cm⁻¹ with the two-level test at 1 cm⁻¹ or the
    /// coefficient test at [`DEFAULT_COEFFICIENT_THRESHOLD`], and 1–1 and 2–2
    /// Darling–Dennison detection at their defaults; polyads diagonalised.
    #[must_use]
    pub fn literature() -> Self {
        Self {
            fermi: gvpt2::Settings::default(),
            fermi_coefficient: Some(DEFAULT_COEFFICIENT_THRESHOLD),
            darling_dennison: Some(DarlingDennison::default()),
            second_order_couplings: false,
        }
    }

    fn validate(&self) -> Result<()> {
        if let Some(c) = self.fermi_coefficient
            && (!c.is_finite() || c <= 0.0)
        {
            return Err(invalid(
                "resonance.fermi_coefficient",
                "expected a positive finite coefficient threshold",
            ));
        }
        if let Some(dd) = &self.darling_dennison {
            for (name, value) in [
                (
                    "resonance.darling_dennison.max_detuning_11",
                    dd.max_detuning_11,
                ),
                (
                    "resonance.darling_dennison.max_detuning_22",
                    dd.max_detuning_22,
                ),
            ] {
                if !value.is_finite() || value <= 0.0 {
                    return Err(invalid(name, "expected a positive finite window in cm⁻¹"));
                }
            }
            for (name, value) in [
                (
                    "resonance.darling_dennison.min_coupling_11",
                    dd.min_coupling_11,
                ),
                (
                    "resonance.darling_dennison.min_coupling_22",
                    dd.min_coupling_22,
                ),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(invalid(
                        name,
                        "expected a non-negative finite coupling in cm⁻¹",
                    ));
                }
            }
            for (name, value) in [
                (
                    "resonance.darling_dennison.min_weighted_11",
                    dd.min_weighted_11,
                ),
                (
                    "resonance.darling_dennison.coefficient_11",
                    dd.coefficient_11,
                ),
            ] {
                if value.is_some_and(|v| !v.is_finite() || v <= 0.0) {
                    return Err(invalid(name, "expected a positive finite threshold"));
                }
            }
        }
        Ok(())
    }

    fn extended(&self) -> bool {
        self.fermi_coefficient.is_some()
            || self.darling_dennison.is_some()
            || self.second_order_couplings
    }
}

/// A Fermi candidate with its coefficient test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FermiCandidate {
    /// The candidate as [`super::gvpt2`] reports it; `treated` is true when
    /// either test passes.
    pub candidate: Candidate,
    /// `|W/Δ|`; infinite at zero detuning.
    pub coefficient: f64,
    /// Whether the two-level test passes.
    pub by_two_level: bool,
    /// Whether the coefficient test passes (false when it is off).
    pub by_coefficient: bool,
}

/// The two Darling–Dennison classes detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DdKind {
    /// `|1_i⟩` with `|1_j⟩`.
    OneOne,
    /// `|2_i⟩` with `|2_j⟩`.
    TwoTwo,
}

/// One Darling–Dennison candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DdCandidate {
    /// 1–1 or 2–2.
    pub kind: DdKind,
    /// `[i, j]`, `i < j`.
    pub modes: [usize; 2],
    /// `ω_i − ω_j` (1–1) or `2ω_i − 2ω_j` (2–2), cm⁻¹.
    pub detuning: f64,
    /// The Van Vleck coupling `K` between the two vibrationless-based states,
    /// cm⁻¹.
    pub coupling: f64,
    /// `|K/Δ|`; infinite at zero detuning.
    pub coefficient: f64,
    /// `|K|/Δ²`, cm; infinite at zero detuning.
    pub weighted: f64,
    /// Whether a test passes and the coupling enters the polyads (unless the
    /// treatment is [`Treatment::Flag`]).
    pub treated: bool,
}

/// One vibrational level from its polyad.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    /// Quanta per mode.
    pub quanta: Vec<usize>,
    /// `G(n) − G(0)`, cm⁻¹: the polyad eigenvalue assigned to this state under
    /// [`Treatment::Variational`], the deperturbed term value otherwise.
    pub energy: f64,
    /// The deperturbed term value, the polyad's diagonal element.
    pub deperturbed: f64,
    /// The polyad states, this one first.
    pub polyad: Vec<Vec<usize>>,
    /// Signed eigenvector components on the polyad states, same order.
    pub coefficients: Vec<f64>,
    /// Their squares.
    pub weights: Vec<f64>,
}

/// Second-order levels with the resonances of [`Settings`] treated, cm⁻¹.
#[derive(Debug, Clone)]
pub struct Resonances {
    /// Harmonic wavenumbers.
    pub harmonic: Vec<f64>,
    /// The treatment applied to every class.
    pub treatment: Treatment,
    /// Every Fermi candidate inside the window.
    pub fermi: Vec<FermiCandidate>,
    /// Every Darling–Dennison candidate inside its window; empty when the
    /// detection is off.
    pub darling_dennison: Vec<DdCandidate>,
    /// `x_ij` with the treated Fermi denominators removed (unless flagging).
    pub anharmonic_constants: Matrix<f64>,
    /// The fundamental of each mode.
    pub fundamentals: Vec<Level>,
    /// Second-order zero-point energy; it has no resonant denominator.
    pub zero_point_energy: f64,
    /// Whether every pair of polyad states is coupled at second order.
    pub second_order_couplings: bool,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
    potential: Potential,
    fermi_treated: Vec<([usize; 3], f64)>,
    dd_treated: Vec<(DdKind, [usize; 2])>,
    base: Option<gvpt2::Gvpt2>,
}

/// Second-order constants of `field` with the resonances of `settings`
/// detected and treated, and the fundamental of every mode.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for invalid thresholds.
/// - [`qemicore_common::QError::Unsupported`] for degenerate modes or a
///   polyad above [`gvpt2::MAX_POLYAD`] states.
/// - [`qemicore_common::QError::Numeric`] for a vanishing denominator that is
///   not removed, or a zeroth-order degeneracy inside a coupling sum.
/// - [`qemicore_common::QError::Cancelled`] from the context.
#[allow(
    clippy::too_many_lines,
    reason = "the delegating path and the extended path share validation and result assembly"
)]
pub fn run(ctx: &Ctx, field: &QuarticForceField, settings: &Settings) -> Result<Resonances> {
    ctx.check_cancelled()?;
    settings.validate()?;
    let potential = Potential::from_field(field);
    if !settings.extended() {
        // Everything is gvpt2's; read its levels back.
        let base = gvpt2::run(ctx, field, &settings.fermi)?;
        let fermi = base
            .candidates
            .iter()
            .map(|c| FermiCandidate {
                candidate: *c,
                coefficient: coefficient(c.coupling, c.detuning),
                by_two_level: c.treated,
                by_coefficient: false,
            })
            .collect();
        let fermi_treated = if settings.fermi.treatment == Treatment::Flag {
            Vec::new()
        } else {
            base.candidates
                .iter()
                .filter(|c| c.treated)
                .map(|c| (c.modes, c.force_constant))
                .collect()
        };
        let mut result = Resonances {
            harmonic: base.harmonic.clone(),
            treatment: base.treatment,
            fermi,
            darling_dennison: Vec::new(),
            anharmonic_constants: base.anharmonic_constants.clone(),
            fundamentals: Vec::new(),
            zero_point_energy: base.zero_point_energy,
            second_order_couplings: false,
            omitted: base.omitted.clone(),
            potential,
            fermi_treated,
            dd_treated: Vec::new(),
            base: None,
        };
        let mut fundamentals = Vec::with_capacity(field.modes());
        for mode in 0..field.modes() {
            let mut quanta = vec![0; field.modes()];
            quanta[mode] = 1;
            let level = base.level(ctx, &quanta)?;
            fundamentals.push(level_from(&level, &base, ctx)?);
        }
        result.fundamentals = fundamentals;
        result.base = Some(base);
        return Ok(result);
    }

    let w = field.harmonic();
    let m = field.modes();
    for i in 0..m {
        for j in (i + 1)..m {
            if (w[i] - w[j]).abs() <= vpt2::DEGENERACY_TOLERANCE * w[i].max(w[j]) {
                return Err(unsupported(
                    format!("GVPT2 with degenerate modes {i} and {j} ({:.4} cm⁻¹)", w[i]),
                    "symmetric- and spherical-top term formulas need the vibrational angular \
                     momentum constants g_tt', which are not computed; use VCI",
                ));
            }
        }
    }
    // gvpt2 validates the Fermi settings; run it for that and for the window.
    if !settings.fermi.max_detuning.is_finite() || settings.fermi.max_detuning <= 0.0 {
        return Err(invalid(
            "gvpt2.max_detuning",
            "expected a positive finite window in cm⁻¹",
        ));
    }
    if !settings.fermi.two_level_threshold.is_finite() || settings.fermi.two_level_threshold < 0.0 {
        return Err(invalid(
            "gvpt2.two_level_threshold",
            "expected a non-negative finite threshold in cm⁻¹",
        ));
    }
    let raw = gvpt2::candidates(field, &settings.fermi);
    let fermi: Vec<FermiCandidate> = raw
        .iter()
        .map(|c| {
            let coefficient = coefficient(c.coupling, c.detuning);
            let by_coefficient = settings
                .fermi_coefficient
                .is_some_and(|threshold| coefficient >= threshold);
            let mut candidate = *c;
            candidate.treated = c.treated || by_coefficient;
            FermiCandidate {
                candidate,
                coefficient,
                by_two_level: c.treated,
                by_coefficient,
            }
        })
        .collect();
    let flag = settings.fermi.treatment == Treatment::Flag;
    let removed: BTreeSet<[usize; 3]> = if flag {
        BTreeSet::new()
    } else {
        fermi
            .iter()
            .filter(|c| c.candidate.treated)
            .map(|c| c.candidate.modes)
            .collect()
    };
    for c in &fermi {
        if c.candidate.detuning == 0.0 && !removed.contains(&c.candidate.modes) {
            let [i, j, k] = c.candidate.modes;
            return Err(numeric(
                "gvpt2",
                format!(
                    "modes {i}, {j} and {k} are in exact Fermi resonance and the resonance is not \
                     removed: the second-order constants are undefined"
                ),
            ));
        }
    }
    let x = gvpt2::constants(ctx, field, &|key| removed.contains(&key))?;
    let zero_point_energy = vpt2::zero_point(field);
    if !x.all_finite() || !zero_point_energy.is_finite() {
        return Err(numeric(
            "gvpt2",
            "non-finite anharmonic constant: a resonance denominator vanishes",
        ));
    }
    let fermi_treated: Vec<([usize; 3], f64)> = if flag {
        Vec::new()
    } else {
        fermi
            .iter()
            .filter(|c| c.candidate.treated)
            .map(|c| (c.candidate.modes, c.candidate.force_constant))
            .collect()
    };
    let mut omitted = vec![
        OmittedTerm::BeyondQuartic,
        OmittedTerm::VibrationalAngularMomentum,
        OmittedTerm::WatsonPseudopotential,
    ];
    omitted.sort_unstable();
    let mut result = Resonances {
        harmonic: w.to_vec(),
        treatment: settings.fermi.treatment,
        fermi,
        darling_dennison: Vec::new(),
        anharmonic_constants: x,
        fundamentals: Vec::new(),
        zero_point_energy,
        second_order_couplings: settings.second_order_couplings && !flag,
        omitted,
        potential,
        fermi_treated,
        dd_treated: Vec::new(),
        base: None,
    };
    if let Some(dd) = &settings.darling_dennison {
        result.darling_dennison = result.detect_darling_dennison(ctx, dd)?;
        if !flag {
            result.dd_treated = result
                .darling_dennison
                .iter()
                .filter(|c| c.treated)
                .map(|c| (c.kind, c.modes))
                .collect();
        }
    }
    let mut fundamentals = Vec::with_capacity(m);
    for mode in 0..m {
        let mut quanta = vec![0; m];
        quanta[mode] = 1;
        fundamentals.push(result.level(ctx, &quanta)?);
    }
    result.fundamentals = fundamentals;
    Ok(result)
}

/// A quantum number as a signed integer (occupations are far below `i64::MAX`).
fn signed(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// `|W/Δ|`, infinite at zero detuning.
fn coefficient(coupling: f64, detuning: f64) -> f64 {
    if detuning == 0.0 {
        f64::INFINITY
    } else {
        (coupling / detuning).abs()
    }
}

/// A [`Level`] from one of [`super::gvpt2`]'s, recomputing the signed
/// coefficients its weights were squared from.
fn level_from(level: &gvpt2::Level, base: &gvpt2::Gvpt2, ctx: &Ctx) -> Result<Level> {
    let coefficients = if level.polyad.len() == 1 {
        vec![1.0]
    } else {
        signed_components(base, ctx, level)?
    };
    Ok(Level {
        quanta: level.quanta.clone(),
        energy: level.energy,
        deperturbed: level.deperturbed,
        polyad: level.polyad.clone(),
        weights: level.weights.clone(),
        coefficients,
    })
}

/// The eigenvector `gvpt2` assigned, rebuilt from the same polyad matrix: the
/// states and treated couplings are reproduced by the first-order elements of
/// [`super::gvpt2::coupling`].
fn signed_components(base: &gvpt2::Gvpt2, ctx: &Ctx, level: &gvpt2::Level) -> Result<Vec<f64>> {
    let size = level.polyad.len();
    let mut matrix = Matrix::zeros(size, size);
    let index: BTreeMap<&Vec<usize>, usize> = level
        .polyad
        .iter()
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect();
    for (a, state) in level.polyad.iter().enumerate() {
        matrix.set(a, a, base.term_value(state)?);
    }
    for c in base.candidates.iter().filter(|c| c.treated) {
        let [i, j, k] = c.modes;
        for (a, state) in level.polyad.iter().enumerate() {
            if state[k] == 0 {
                continue;
            }
            let mut partner = state.clone();
            partner[k] -= 1;
            partner[i] += 1;
            partner[j] += 1;
            if let Some(b) = index.get(&partner) {
                let element = gvpt2::coupling(state, [i, j, k], c.force_constant);
                matrix.set(a, *b, element);
                matrix.set(*b, a, element);
            }
        }
    }
    let (_, vectors) = eigh_scaled(ctx, &matrix)?;
    let root = gvpt2::assign(&vectors)[0];
    Ok((0..size).map(|s| vectors.get(s, root)).collect())
}

impl Resonances {
    /// `G(n) − G(0)` from the constants, cm⁻¹.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for the wrong number of
    /// quanta.
    pub fn term_value(&self, quanta: &[usize]) -> Result<f64> {
        if quanta.len() != self.harmonic.len() {
            return Err(invalid(
                "resonance.quanta",
                format!(
                    "expected {} quantum numbers, got {}",
                    self.harmonic.len(),
                    quanta.len()
                ),
            ));
        }
        let x = &self.anharmonic_constants;
        let mut value = 0.0;
        for (i, ni) in quanta.iter().enumerate() {
            let ni = *ni as f64;
            value += self.harmonic[i] * ni + x.get(i, i) * (ni * ni + ni);
            for (j, nj) in quanta.iter().enumerate().skip(i + 1) {
                let nj = *nj as f64;
                value += x.get(i, j) * (ni * nj + 0.5 * (ni + nj));
            }
        }
        Ok(value)
    }

    /// Whether the coupling between configurations `a` and `b` is a treated
    /// resonance: their difference is a treated Fermi or Darling–Dennison
    /// pattern. Always false under [`Treatment::Flag`].
    #[must_use]
    pub fn resonant(&self, a: &[usize], b: &[usize]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        let diff: Vec<i64> = a
            .iter()
            .zip(b)
            .map(|(x, y)| signed(*y) - signed(*x))
            .collect();
        let matches = |pattern: &[(usize, i64)]| -> bool {
            for sign in [1_i64, -1] {
                let mut expected = vec![0_i64; diff.len()];
                for (mode, change) in pattern {
                    expected[*mode] += sign * change;
                }
                if expected == diff {
                    return true;
                }
            }
            false
        };
        self.fermi_treated
            .iter()
            .any(|([i, j, k], _)| matches(&[(*i, 1), (*j, 1), (*k, -1)]))
            || self.dd_treated.iter().any(|(kind, [i, j])| match kind {
                DdKind::OneOne => matches(&[(*i, 1), (*j, -1)]),
                DdKind::TwoTwo => matches(&[(*i, 2), (*j, -2)]),
            })
    }

    pub(crate) fn potential(&self) -> &Potential {
        &self.potential
    }

    /// The level with `quanta`, in its polyad under
    /// [`Treatment::Variational`].
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for the wrong number of
    /// quanta; [`qemicore_common::QError::Unsupported`] for a polyad above
    /// [`gvpt2::MAX_POLYAD`]; [`qemicore_common::QError::Numeric`] from a
    /// coupling sum; and the eigensolver's errors.
    pub fn level(&self, ctx: &Ctx, quanta: &[usize]) -> Result<Level> {
        if let Some(base) = &self.base {
            let level = base.level(ctx, quanta)?;
            return level_from(&level, base, ctx);
        }
        let deperturbed = self.term_value(quanta)?;
        let single = || Level {
            quanta: quanta.to_vec(),
            energy: deperturbed,
            deperturbed,
            polyad: vec![quanta.to_vec()],
            coefficients: vec![1.0],
            weights: vec![1.0],
        };
        if self.treatment != Treatment::Variational
            || (self.fermi_treated.is_empty() && self.dd_treated.is_empty())
        {
            return Ok(single());
        }
        let (states, first_order) = self.polyad(quanta)?;
        let size = states.len();
        if size == 1 {
            return Ok(single());
        }
        let configs: Vec<Config> = states
            .iter()
            .map(|s| sparse::config(s))
            .collect::<Result<_>>()?;
        let members: BTreeSet<Config> = configs.iter().cloned().collect();
        let in_model = |k: &[u8]| members.contains(k);
        let mut matrix = Matrix::zeros(size, size);
        let mut coupled = vec![vec![false; size]; size];
        for (index, state) in states.iter().enumerate() {
            matrix.set(index, index, self.term_value(state)?);
        }
        for (a, b, element) in &first_order {
            matrix.set(*a, *b, *element);
            matrix.set(*b, *a, *element);
            coupled[*a][*b] = true;
            coupled[*b][*a] = true;
        }
        for a in 0..size {
            for b in (a + 1)..size {
                if coupled[a][b] {
                    continue;
                }
                let dd = self.dd_pair(&states[a], &states[b]);
                if !dd && !self.second_order_couplings {
                    continue;
                }
                if self.cubic_connected(&states[a], &states[b]) {
                    // An untreated first-order coupling: its second-order
                    // effect is already in both diagonal elements.
                    continue;
                }
                ctx.check_cancelled()?;
                let element =
                    sparse::van_vleck(&self.potential, &configs[a], &configs[b], &in_model)?;
                matrix.set(a, b, element);
                matrix.set(b, a, element);
            }
        }
        let (values, vectors) = eigh_scaled(ctx, &matrix)?;
        let root = gvpt2::assign(&vectors)[0];
        let coefficients: Vec<f64> = (0..size).map(|s| vectors.get(s, root)).collect();
        Ok(Level {
            quanta: quanta.to_vec(),
            energy: values[root],
            deperturbed,
            polyad: states,
            weights: coefficients.iter().map(|c| c * c).collect(),
            coefficients,
        })
    }

    /// Whether `a` and `b` differ by a treated Darling–Dennison pattern.
    fn dd_pair(&self, a: &[usize], b: &[usize]) -> bool {
        let diff: Vec<i64> = a
            .iter()
            .zip(b)
            .map(|(x, y)| signed(*y) - signed(*x))
            .collect();
        self.dd_treated.iter().any(|(kind, [i, j])| {
            let step = if *kind == DdKind::OneOne { 1 } else { 2 };
            [step, -step].into_iter().any(|s| {
                diff.iter().enumerate().all(|(mode, d)| {
                    let expected = if mode == *i {
                        s
                    } else if mode == *j {
                        -s
                    } else {
                        0
                    };
                    *d == expected
                })
            })
        })
    }

    /// Whether a cubic term connects `a` and `b`.
    fn cubic_connected(&self, a: &[usize], b: &[usize]) -> bool {
        let Ok(ka) = sparse::config(a) else {
            return false;
        };
        let Ok(kb) = sparse::config(b) else {
            return false;
        };
        let mut found = false;
        sparse::apply(&self.potential.cubic, &kb, &mut |bra, element| {
            if element != 0.0 && bra == ka.as_slice() {
                found = true;
            }
        });
        found
    }

    /// The states the treated couplings connect to `quanta`, breadth first —
    /// Fermi couplings in the order of [`super::gvpt2`], then
    /// Darling–Dennison steps — and the first-order (Fermi) elements among
    /// them as `(row, column, element)`.
    #[allow(
        clippy::type_complexity,
        reason = "a private helper returning the basis and its sparse couplings"
    )]
    fn polyad(&self, quanta: &[usize]) -> Result<(Vec<Vec<usize>>, Vec<(usize, usize, f64)>)> {
        let mut states = vec![quanta.to_vec()];
        let mut index: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        index.insert(quanta.to_vec(), 0);
        let mut couplings = Vec::new();
        let mut next = 0;
        while next < states.len() {
            let state = states[next].clone();
            for ([i, j, k], phi) in &self.fermi_treated {
                let (i, j, k) = (*i, *j, *k);
                if state[k] >= 1 {
                    let mut partner = state.clone();
                    partner[k] -= 1;
                    partner[i] += 1;
                    partner[j] += 1;
                    let element = gvpt2::coupling(&state, [i, j, k], *phi);
                    link(
                        &mut states,
                        &mut index,
                        &mut couplings,
                        next,
                        partner,
                        Some(element),
                    )?;
                }
                let enough = if i == j {
                    state[i] >= 2
                } else {
                    state[i] >= 1 && state[j] >= 1
                };
                if enough {
                    let mut partner = state.clone();
                    partner[k] += 1;
                    partner[i] -= 1;
                    partner[j] -= 1;
                    let element = gvpt2::coupling(&partner, [i, j, k], *phi);
                    link(
                        &mut states,
                        &mut index,
                        &mut couplings,
                        next,
                        partner,
                        Some(element),
                    )?;
                }
            }
            for (kind, [i, j]) in &self.dd_treated {
                let step = if *kind == DdKind::OneOne { 1 } else { 2 };
                for (from, to) in [(*j, *i), (*i, *j)] {
                    if state[from] >= step {
                        let mut partner = state.clone();
                        partner[from] -= step;
                        partner[to] += step;
                        link(&mut states, &mut index, &mut couplings, next, partner, None)?;
                    }
                }
            }
            next += 1;
        }
        Ok((states, couplings))
    }

    /// Every Darling–Dennison pair inside its window, with its coupling and
    /// tests.
    fn detect_darling_dennison(&self, ctx: &Ctx, dd: &DarlingDennison) -> Result<Vec<DdCandidate>> {
        let w = &self.harmonic;
        let m = w.len();
        let mut found = Vec::new();
        for i in 0..m {
            for j in (i + 1)..m {
                for (kind, step, window) in [
                    (DdKind::OneOne, 1_u8, dd.max_detuning_11),
                    (DdKind::TwoTwo, 2_u8, dd.max_detuning_22),
                ] {
                    let detuning = f64::from(step) * (w[i] - w[j]);
                    if detuning.abs() >= window {
                        continue;
                    }
                    ctx.check_cancelled()?;
                    let mut a = vec![0_usize; m];
                    a[i] = usize::from(step);
                    let mut b = vec![0_usize; m];
                    b[j] = usize::from(step);
                    let model = self.fermi_neighbourhood(&[a.clone(), b.clone()])?;
                    let in_model = |k: &[u8]| model.contains(k);
                    let coupling = sparse::van_vleck(
                        &self.potential,
                        &sparse::config(&a)?,
                        &sparse::config(&b)?,
                        &in_model,
                    )?;
                    let coefficient = coefficient(coupling, detuning);
                    let weighted = if detuning == 0.0 {
                        f64::INFINITY
                    } else {
                        coupling.abs() / (detuning * detuning)
                    };
                    let treated = match kind {
                        DdKind::OneOne => {
                            coupling.abs() >= dd.min_coupling_11
                                || dd.min_weighted_11.is_some_and(|t| weighted >= t)
                                || dd.coefficient_11.is_some_and(|t| coefficient >= t)
                        }
                        DdKind::TwoTwo => coupling.abs() >= dd.min_coupling_22,
                    };
                    found.push(DdCandidate {
                        kind,
                        modes: [i, j],
                        detuning,
                        coupling,
                        coefficient,
                        weighted,
                        treated,
                    });
                }
            }
        }
        Ok(found)
    }

    /// `states` and every configuration one treated Fermi step away from
    /// them.
    fn fermi_neighbourhood(&self, states: &[Vec<usize>]) -> Result<BTreeSet<Config>> {
        let mut out = BTreeSet::new();
        for state in states {
            out.insert(sparse::config(state)?);
            for ([i, j, k], _) in &self.fermi_treated {
                let (i, j, k) = (*i, *j, *k);
                if state[k] >= 1 {
                    let mut p = state.clone();
                    p[k] -= 1;
                    p[i] += 1;
                    p[j] += 1;
                    out.insert(sparse::config(&p)?);
                }
                let enough = if i == j {
                    state[i] >= 2
                } else {
                    state[i] >= 1 && state[j] >= 1
                };
                if enough {
                    let mut p = state.clone();
                    p[k] += 1;
                    p[i] -= 1;
                    p[j] -= 1;
                    out.insert(sparse::config(&p)?);
                }
            }
        }
        Ok(out)
    }
}

/// Add `partner` to the polyad if new, and a first-order coupling from
/// `from` to it once.
fn link(
    states: &mut Vec<Vec<usize>>,
    index: &mut BTreeMap<Vec<usize>, usize>,
    couplings: &mut Vec<(usize, usize, f64)>,
    from: usize,
    partner: Vec<usize>,
    element: Option<f64>,
) -> Result<()> {
    let to = if let Some(found) = index.get(&partner) {
        *found
    } else {
        if states.len() == gvpt2::MAX_POLYAD {
            return Err(unsupported(
                format!("a GVPT2 polyad of more than {} states", gvpt2::MAX_POLYAD),
                "the treated resonances connect this level to too many others; tighten the \
                 thresholds, or use VCI",
            ));
        }
        states.push(partner.clone());
        index.insert(partner, states.len() - 1);
        states.len() - 1
    };
    if let Some(element) = element
        && to > from
    {
        couplings.push((from, to, element));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dyad() -> QuarticForceField {
        QuarticForceField::new(
            &[1000.0, 2010.0, 1450.0],
            &[
                ([0, 0, 1], 40.0),
                ([0, 1, 2], 25.0),
                ([1, 1, 1], -90.0),
                ([0, 0, 0], -60.0),
            ],
            &[([0, 0, 0, 0], 20.0), ([0, 0, 1, 1], -8.0)],
        )
        .unwrap()
    }

    #[test]
    fn with_nothing_added_the_levels_are_gvpt2_bit_for_bit() {
        let ctx = Ctx::new();
        let field = dyad();
        let base = gvpt2::run(&ctx, &field, &gvpt2::Settings::default()).unwrap();
        let ours = run(&ctx, &field, &Settings::default()).unwrap();
        for (a, b) in base.fundamentals.iter().zip(&ours.fundamentals) {
            assert_eq!(a.energy.to_bits(), b.energy.to_bits());
            assert_eq!(a.polyad, b.polyad);
            for (wa, (wb, cb)) in a.weights.iter().zip(b.weights.iter().zip(&b.coefficients)) {
                assert_eq!(wa.to_bits(), wb.to_bits());
                assert!((cb * cb - wa).abs() < 1e-12);
            }
        }
    }

    /// The extended path with no extra resonance found reproduces the base
    /// levels: switching on Darling–Dennison detection where no two modes are
    /// close changes nothing.
    #[test]
    fn the_extended_path_agrees_with_the_base_when_it_finds_nothing_new() {
        let ctx = Ctx::new();
        let field = dyad();
        let base = gvpt2::run(&ctx, &field, &gvpt2::Settings::default()).unwrap();
        let settings = Settings {
            darling_dennison: Some(DarlingDennison::default()),
            ..Settings::default()
        };
        let ours = run(&ctx, &field, &settings).unwrap();
        assert!(ours.darling_dennison.iter().all(|c| !c.treated));
        for (a, b) in base.fundamentals.iter().zip(&ours.fundamentals) {
            assert!(
                (a.energy - b.energy).abs() < 1e-9,
                "{} {}",
                a.energy,
                b.energy
            );
            assert_eq!(a.polyad, b.polyad);
        }
    }

    /// Two near-degenerate stretches coupled by `φ_0001` (first-order 1–1
    /// coupling `φ/8`) and through a soft mode at second order: the
    /// Darling–Dennison polyad follows the dense VCI of the same Hamiltonian,
    /// where plain GVPT2 misses the coupling entirely.
    #[test]
    fn a_darling_dennison_dyad_follows_the_variational_levels() {
        use crate::anharmonic::{vci, watson};
        let ctx = Ctx::new();
        let field = QuarticForceField::new(
            &[3000.0, 3015.0, 1500.0],
            &[([0, 0, 2], 30.0), ([1, 1, 2], -40.0), ([0, 1, 2], 25.0)],
            &[
                ([0, 0, 0, 0], 60.0),
                ([1, 1, 1, 1], 60.0),
                ([2, 2, 2, 2], 20.0),
                ([0, 0, 0, 1], 100.0),
                ([0, 1, 1, 1], 40.0),
            ],
        )
        .unwrap();
        let plain = run(&ctx, &field, &Settings::default()).unwrap();
        let settings = Settings {
            darling_dennison: Some(DarlingDennison::default()),
            ..Settings::default()
        };
        let dd = run(&ctx, &field, &settings).unwrap();
        let one_one = dd
            .darling_dennison
            .iter()
            .find(|c| c.kind == DdKind::OneOne && c.modes == [0, 1])
            .unwrap();
        assert!(one_one.treated, "{one_one:?}");
        let h = watson::from_force_field(&field, &[10, 10, 10]).unwrap();
        let exact = vci::run(
            &ctx,
            &h,
            None,
            &vci::Settings {
                max_total_quanta: 8,
                states: 6,
                convergence_levels: 1,
                ..vci::Settings::default()
            },
        )
        .unwrap();
        // The stretch fundamentals, picked by their leading configuration.
        let mut variational: Vec<f64> = exact
            .states
            .iter()
            .filter(|s| {
                let o = &s.leading().occupation;
                (o[0] + o[1] == 1) && o[2] == 0
            })
            .map(|s| s.excitation)
            .collect();
        variational.sort_by(f64::total_cmp);
        let mut ours = [dd.fundamentals[0].energy, dd.fundamentals[1].energy];
        ours.sort_by(f64::total_cmp);
        let mut old = [plain.fundamentals[0].energy, plain.fundamentals[1].energy];
        old.sort_by(f64::total_cmp);
        for k in 0..2 {
            let with = (ours[k] - variational[k]).abs();
            let without = (old[k] - variational[k]).abs();
            assert!(with < without, "level {k}: {with} vs {without}");
            assert!(with < 1.0, "level {k}: {} vs {}", ours[k], variational[k]);
        }
        assert_eq!(dd.fundamentals[0].polyad.len(), 2);
    }

    /// A coefficient test catches a strongly mixing coupling whose two-level
    /// error is below the energy threshold.
    #[test]
    fn the_coefficient_test_treats_what_the_energy_test_misses() {
        let ctx = Ctx::new();
        // W = φ/4 = 5, Δ = 2·1000 − 1980 = 20: W⁴/Δ³ = 0.078 < 1, |W/Δ| = 0.25.
        let field = QuarticForceField::new(&[1000.0, 1980.0], &[([0, 0, 1], 20.0)], &[]).unwrap();
        let energy_only = run(&ctx, &field, &Settings::default()).unwrap();
        assert!(!energy_only.fermi[0].candidate.treated);
        let settings = Settings {
            fermi_coefficient: Some(0.2),
            ..Settings::default()
        };
        let both = run(&ctx, &field, &settings).unwrap();
        assert!(both.fermi[0].candidate.treated && both.fermi[0].by_coefficient);
        assert_eq!(both.fundamentals[1].polyad.len(), 2);
        assert!(both.resonant(&[0, 1], &[2, 0]));
        assert!(!energy_only.resonant(&[0, 1], &[2, 0]));
    }

    /// Two modes 0.23 cm⁻¹ apart after anharmonic shifts, coupled only at
    /// second order (through a 1350 cm⁻¹ mode by `φ_012` and the
    /// semi-diagonal cubics; no quartic coupling): the 1–1 and 2–2
    /// Van Vleck elements reproduce the variational splitting of the
    /// fundamentals and the overtone triad, which plain GVPT2 leaves
    /// unsplit. A wrong weight on the second-order sum — the ½ or either
    /// denominator — shows up directly in the 0.31 cm⁻¹ splitting.
    #[test]
    fn second_order_darling_dennison_couplings_split_as_the_variational_levels() {
        use crate::anharmonic::{vci, watson};
        let ctx = Ctx::new();
        let field = QuarticForceField::new(
            &[3000.0, 2999.77, 1350.0],
            &[
                ([0, 1, 2], 60.0),
                ([0, 0, 2], 80.0),
                ([1, 1, 2], -70.0),
                ([2, 2, 2], -50.0),
            ],
            &[
                ([0, 0, 0, 0], 40.0),
                ([1, 1, 1, 1], 45.0),
                ([2, 2, 2, 2], 20.0),
            ],
        )
        .unwrap();
        let plain = run(&ctx, &field, &Settings::default()).unwrap();
        let settings = Settings {
            darling_dennison: Some(DarlingDennison {
                min_coupling_11: 0.0,
                min_coupling_22: 0.0,
                ..DarlingDennison::default()
            }),
            ..Settings::default()
        };
        let dd = run(&ctx, &field, &settings).unwrap();
        let h = watson::from_force_field(&field, &[10, 10, 14]).unwrap();
        let exact = vci::run(
            &ctx,
            &h,
            None,
            &vci::Settings {
                max_total_quanta: 9,
                states: 16,
                convergence_levels: 1,
                ..vci::Settings::default()
            },
        )
        .unwrap();
        for (total, bands, tolerance) in [
            (1, vec![[1, 0, 0], [0, 1, 0]], 0.02),
            (2, vec![[2, 0, 0], [1, 1, 0], [0, 2, 0]], 0.1),
        ] {
            let mut variational: Vec<f64> = exact
                .states
                .iter()
                .filter(|s| {
                    let o = &s.leading().occupation;
                    o[0] + o[1] == total && o[2] == 0
                })
                .map(|s| s.excitation)
                .collect();
            variational.sort_by(f64::total_cmp);
            assert_eq!(variational.len(), bands.len());
            let sorted = |levels: &Resonances| {
                let mut out: Vec<f64> = bands
                    .iter()
                    .map(|q| levels.level(&ctx, q).unwrap().energy)
                    .collect();
                out.sort_by(f64::total_cmp);
                out
            };
            let (with, without) = (sorted(&dd), sorted(&plain));
            for k in 0..bands.len() {
                let error = (with[k] - variational[k]).abs();
                assert!(
                    error < tolerance,
                    "{total} quanta, level {k}: {} vs {}",
                    with[k],
                    variational[k]
                );
                assert!((without[k] - variational[k]).abs() > 2.0 * error);
            }
        }
    }
}
