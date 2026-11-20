//! Second-order perturbation theory with its Fermi resonances treated.
//!
//! # What [`super::vpt2`] leaves, and what this adds
//!
//! [`super::vpt2`] flags a small denominator `ω_i + ω_j − ω_k` by the size of
//! the error it causes and keeps the resonant term in every constant. This
//! module runs the same second-order theory with three changes, each stated
//! on the result:
//!
//! 1. **Detection by a window.** Every cubic coupling whose detuning
//!    `Δ = ω_i + ω_j − ω_k` (`i = j` for the overtone `2ω_i ≈ ω_k`) lies
//!    within [`Settings::max_detuning`] is a [`Candidate`], reported with its
//!    detuning, its coupling matrix element `W` — `φ_iik/4` for an overtone,
//!    `φ_ijk/(2√2)` for a combination, both between the vibrationless
//!    `|1_k⟩` and `|2_i⟩` or `|1_i 1_j⟩` — and the two-level error
//!    `|W⁴/Δ³|` of [`super::vpt2`]. A candidate is **treated** when that error
//!    reaches [`Settings::two_level_threshold`]: the window says the states
//!    are close, the test says the second-order expansion of their coupling
//!    is wrong by more than the threshold.
//! 2. **Deperturbation.** For a treated resonance the term with that
//!    denominator is removed from every anharmonic constant it enters:
//!    `−½/(2ω_i − ω_k)` from the bracket of `x_ii` and `1/(2ω_i − ω_k)` from
//!    that of `x_ik` for an overtone; `−1/(ω_i + ω_j − ω_k)` from `x_ij` and
//!    `1/(ω_i + ω_j − ω_k)` from `x_ik` and from `x_jk` for a combination.
//!    Removing exactly these leaves every term value `G(n) − G(0)` without
//!    the second-order contribution of the resonant coupling and with
//!    everything else — for every `n`, not only the states that name the
//!    resonance (the constant left over enters `G₀`, which has no resonant
//!    denominator and is the second-order value of [`super::vpt2`]).
//! 3. **The variational step.** A level is found in its **polyad**: the
//!    states that a treated coupling connects to it, and those connected to
//!    them in turn, `n → n + e_i + e_j − e_k`. Their deperturbed term values
//!    are the diagonal of a small matrix, the first-order couplings
//!
//!    ```text
//!    ⟨n + 2e_i − e_k|V|n⟩ = (φ_iik/2) · √((n_i+1)(n_i+2))/2 · √(n_k/2)
//!    ⟨n + e_i + e_j − e_k|V|n⟩ = φ_ijk · √((n_i+1)/2) · √((n_j+1)/2) · √(n_k/2)
//!    ```
//!
//!    its off-diagonal, and the eigenvalues replace the deperturbed values.
//!    Each eigenvalue is assigned to the basis state of largest weight,
//!    taken greedily from the largest weight down, so that a strongly mixed
//!    pair is still labelled one way; [`Level::weights`] says how mixed.
//!
//! [`Treatment`] selects how far to go: flag only, deperturb, or deperturb and
//! diagonalize. With nothing treated every number equals [`super::vpt2`]'s
//! bit for bit; `src/anharmonic/gvpt2.rs`'s tests check that.
//!
//! # What it is validated against
//!
//! `tests/anharmonic_resonance.rs` diagonalises two coupled oscillators with
//! a cubic coupling in a product basis, independently of this crate, at a
//! 2:1 resonance. The variational treatment follows the exact dyad where
//! plain second order is off by the resonant term.
//!
//! # What is not here
//!
//! Only the cubic (Fermi) resonances of `ω_i + ω_j ≈ ω_k`. Darling–Dennison
//! resonances (`2ω_i ≈ 2ω_j`, coupled through quartic and second-order cubic
//! terms) are neither detected nor treated, and the polyad couplings are
//! first order: the second-order corrections to the off-diagonal elements
//! that some programs add are not. Coriolis terms are omitted as in the rest
//! of the family, and degenerate modes are refused as in [`super::vpt2`].

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use super::force_field::QuarticForceField;
use super::vpt2::{self, ResonanceKind};
use super::{OmittedTerm, eigh_scaled, invalid, numeric, unsupported};

/// Default detuning window, in cm⁻¹: a coupling whose `|ω_i + ω_j − ω_k|` is
/// at most this is a candidate.
pub const DEFAULT_MAX_DETUNING: f64 = 200.0;

/// Default threshold on the two-level error `|W⁴/Δ³|`, in cm⁻¹, for a
/// candidate to be treated: the default of [`super::vpt2`].
pub const DEFAULT_TWO_LEVEL_THRESHOLD: f64 = 1.0;

/// Largest polyad diagonalised. A level whose polyad would be larger is
/// refused rather than cut.
pub const MAX_POLYAD: usize = 64;

/// How far the treatment goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Treatment {
    /// Detect and report; the constants and levels are [`super::vpt2`]'s.
    Flag,
    /// Remove the treated resonant terms from the constants; levels are
    /// the deperturbed term values, with no coupling restored.
    Deperturbed,
    /// Deperturb, then diagonalise each level's polyad.
    Variational,
}

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest `|ω_i + ω_j − ω_k|`, cm⁻¹, of a candidate.
    pub max_detuning: f64,
    /// Smallest `|W⁴/Δ³|`, cm⁻¹, of a treated candidate.
    pub two_level_threshold: f64,
    /// What is done with the treated candidates.
    pub treatment: Treatment,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_detuning: DEFAULT_MAX_DETUNING,
            two_level_threshold: DEFAULT_TWO_LEVEL_THRESHOLD,
            treatment: Treatment::Variational,
        }
    }
}

/// One coupling inside the detuning window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Overtone or combination.
    pub kind: ResonanceKind,
    /// `[i, j, k]` with `ω_i + ω_j ≈ ω_k`, `i ≤ j`; `i == j` for an
    /// overtone.
    pub modes: [usize; 3],
    /// `ω_i + ω_j − ω_k`, cm⁻¹.
    pub detuning: f64,
    /// `φ_ijk`, cm⁻¹.
    pub force_constant: f64,
    /// `W = ⟨1_k|V|2_i⟩` or `⟨1_k|V|1_i 1_j⟩`, cm⁻¹.
    pub coupling: f64,
    /// `|W⁴/Δ³|`, cm⁻¹; infinite at zero detuning.
    pub two_level_error: f64,
    /// Whether the candidate passes [`Settings::two_level_threshold`] and is
    /// removed from the constants (unless the treatment is
    /// [`Treatment::Flag`]).
    pub treated: bool,
}

/// One vibrational level.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    /// Quanta per mode.
    pub quanta: Vec<usize>,
    /// `G(n) − G(0)`, cm⁻¹: the polyad eigenvalue assigned to this state
    /// under [`Treatment::Variational`], the term value of the constants
    /// otherwise.
    pub energy: f64,
    /// The term value of the constants, the polyad's diagonal element.
    pub deperturbed: f64,
    /// The states of the polyad, this one first, then in the order the
    /// couplings reach them. One state when nothing couples to it.
    pub polyad: Vec<Vec<usize>>,
    /// Weight of each polyad state in the eigenvector assigned to this
    /// state; they sum to one.
    pub weights: Vec<f64>,
}

/// Second-order constants and levels with Fermi resonances treated, cm⁻¹.
#[derive(Debug, Clone, PartialEq)]
pub struct Gvpt2 {
    /// Harmonic wavenumbers.
    pub harmonic: Vec<f64>,
    /// The treatment applied.
    pub treatment: Treatment,
    /// Every coupling inside the window, ordered by first mode, second mode,
    /// then third.
    pub candidates: Vec<Candidate>,
    /// `x_ij`, symmetric: with the treated terms removed unless the treatment
    /// is [`Treatment::Flag`].
    pub anharmonic_constants: Matrix<f64>,
    /// The fundamental of each mode, as [`Gvpt2::level`] gives it.
    pub fundamentals: Vec<Level>,
    /// Second-order energy of the vibrationless state; it has no resonant
    /// denominator and equals [`super::vpt2`]'s.
    pub zero_point_energy: f64,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
    /// Treated couplings as `(state, partner) → element`, partner the state
    /// with more quanta in `i`, `j` and fewer in `k`, keyed by `[i, j, k]`.
    treated: Vec<([usize; 3], f64)>,
}

/// Second-order constants of `field` with the resonances of `settings`
/// detected and treated, and the fundamental of every mode.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for a non-positive or
///   non-finite window, or a negative or non-finite threshold.
/// - [`qemicore_common::QError::Unsupported`] for exactly degenerate modes,
///   and for a fundamental whose polyad exceeds [`MAX_POLYAD`] states.
/// - [`qemicore_common::QError::Numeric`] for a vanishing denominator that is
///   not removed — any exact resonance under [`Treatment::Flag`] — or a
///   non-finite constant.
/// - [`qemicore_common::QError::Cancelled`] from the context.
pub fn run(ctx: &Ctx, field: &QuarticForceField, settings: &Settings) -> Result<Gvpt2> {
    ctx.check_cancelled()?;
    if !settings.max_detuning.is_finite() || settings.max_detuning <= 0.0 {
        return Err(invalid(
            "gvpt2.max_detuning",
            "expected a positive finite window in cm⁻¹",
        ));
    }
    if !settings.two_level_threshold.is_finite() || settings.two_level_threshold < 0.0 {
        return Err(invalid(
            "gvpt2.two_level_threshold",
            "expected a non-negative finite threshold in cm⁻¹",
        ));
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

    let candidates = candidates(field, settings);
    let removed: BTreeSet<[usize; 3]> = if settings.treatment == Treatment::Flag {
        BTreeSet::new()
    } else {
        candidates
            .iter()
            .filter(|c| c.treated)
            .map(|c| c.modes)
            .collect()
    };
    for candidate in &candidates {
        if candidate.detuning == 0.0 && !removed.contains(&candidate.modes) {
            let [i, j, k] = candidate.modes;
            return Err(numeric(
                "gvpt2",
                format!(
                    "modes {i}, {j} and {k} are in exact Fermi resonance (ω_i + ω_j = ω_k with \
                     φ = {:.4} cm⁻¹) and the resonance is not removed: the second-order \
                     constants are undefined",
                    candidate.force_constant
                ),
            ));
        }
    }
    let x = constants(ctx, field, &|key| removed.contains(&key))?;
    let zero_point_energy = vpt2::zero_point(field);
    if !x.all_finite() || !zero_point_energy.is_finite() {
        return Err(numeric(
            "gvpt2",
            "non-finite anharmonic constant: a resonance denominator vanishes",
        ));
    }
    let mut omitted = vec![
        OmittedTerm::BeyondQuartic,
        OmittedTerm::VibrationalAngularMomentum,
        OmittedTerm::WatsonPseudopotential,
    ];
    omitted.sort_unstable();
    let treated = if settings.treatment == Treatment::Variational {
        candidates
            .iter()
            .filter(|c| c.treated)
            .map(|c| (c.modes, c.force_constant))
            .collect()
    } else {
        Vec::new()
    };
    let mut result = Gvpt2 {
        harmonic: w.to_vec(),
        treatment: settings.treatment,
        candidates,
        anharmonic_constants: x,
        fundamentals: Vec::new(),
        zero_point_energy,
        omitted,
        treated,
    };
    let mut fundamentals = Vec::with_capacity(m);
    for mode in 0..m {
        let mut quanta = vec![0; m];
        quanta[mode] = 1;
        fundamentals.push(result.level(ctx, &quanta)?);
    }
    result.fundamentals = fundamentals;
    Ok(result)
}

impl Gvpt2 {
    /// `G(n) − G(0)` from the constants, cm⁻¹: the deperturbed term value
    /// unless the treatment is [`Treatment::Flag`].
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] if `quanta` does not have
    /// one entry per mode.
    pub fn term_value(&self, quanta: &[usize]) -> Result<f64> {
        if quanta.len() != self.harmonic.len() {
            return Err(invalid(
                "gvpt2.quanta",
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

    /// The level with `quanta`, in its polyad under
    /// [`Treatment::Variational`].
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for the wrong number of
    /// quanta; [`qemicore_common::QError::Unsupported`] for a polyad of more
    /// than [`MAX_POLYAD`] states; and the eigensolver's errors.
    pub fn level(&self, ctx: &Ctx, quanta: &[usize]) -> Result<Level> {
        let deperturbed = self.term_value(quanta)?;
        if self.treated.is_empty() {
            return Ok(Level {
                quanta: quanta.to_vec(),
                energy: deperturbed,
                deperturbed,
                polyad: vec![quanta.to_vec()],
                weights: vec![1.0],
            });
        }
        let (states, couplings) = self.polyad(quanta)?;
        let size = states.len();
        let mut matrix = Matrix::zeros(size, size);
        for (index, state) in states.iter().enumerate() {
            matrix.set(index, index, self.term_value(state)?);
        }
        for (a, b, element) in couplings {
            matrix.set(a, b, element);
            matrix.set(b, a, element);
        }
        let (values, vectors) = eigh_scaled(ctx, &matrix)?;
        let assigned = assign(&vectors);
        let root = assigned[0];
        Ok(Level {
            quanta: quanta.to_vec(),
            energy: values[root],
            deperturbed,
            polyad: states,
            weights: (0..size).map(|s| vectors.get(s, root).powi(2)).collect(),
        })
    }

    /// The states the treated couplings connect to `quanta`, breadth first,
    /// and the couplings among them as `(row, column, element)`.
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
            for ([i, j, k], phi) in &self.treated {
                let (i, j, k) = (*i, *j, *k);
                // Up: one quantum of k into i and j.
                if state[k] >= 1 {
                    let mut partner = state.clone();
                    partner[k] -= 1;
                    partner[i] += 1;
                    partner[j] += 1;
                    let element = coupling(&state, [i, j, k], *phi);
                    link(
                        &mut states,
                        &mut index,
                        &mut couplings,
                        next,
                        partner,
                        element,
                    )?;
                }
                // Down: the reverse, from the partner's side.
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
                    let element = coupling(&partner, [i, j, k], *phi);
                    link(
                        &mut states,
                        &mut index,
                        &mut couplings,
                        next,
                        partner,
                        element,
                    )?;
                }
            }
            next += 1;
        }
        Ok((states, couplings))
    }
}

/// Add `partner` to the polyad if new, and the coupling from `from` to it
/// once.
fn link(
    states: &mut Vec<Vec<usize>>,
    index: &mut BTreeMap<Vec<usize>, usize>,
    couplings: &mut Vec<(usize, usize, f64)>,
    from: usize,
    partner: Vec<usize>,
    element: f64,
) -> Result<()> {
    let to = if let Some(found) = index.get(&partner) {
        *found
    } else {
        if states.len() == MAX_POLYAD {
            return Err(unsupported(
                format!("a GVPT2 polyad of more than {MAX_POLYAD} states"),
                "the treated resonances connect this level to too many others; lower the window \
                 or raise the two-level threshold, or use VCI",
            ));
        }
        states.push(partner.clone());
        index.insert(partner, states.len() - 1);
        states.len() - 1
    };
    if to > from {
        couplings.push((from, to, element));
    }
    Ok(())
}

/// `⟨n + e_i + e_j − e_k|V₃|n⟩` with `V₃ = (1/6) Σ φ q q q`.
pub(super) fn coupling(lower: &[usize], [i, j, k]: [usize; 3], phi: f64) -> f64 {
    let nk = lower[k] as f64;
    if i == j {
        let ni = lower[i] as f64;
        0.5 * phi * 0.5 * ((ni + 1.0) * (ni + 2.0)).sqrt() * (nk / 2.0).sqrt()
    } else {
        let (ni, nj) = (lower[i] as f64, lower[j] as f64);
        phi * ((ni + 1.0) * 0.5).sqrt() * ((nj + 1.0) * 0.5).sqrt() * (nk * 0.5).sqrt()
    }
}

/// For each basis state, the eigenvector assigned to it: pairs taken from
/// the largest weight down, each state and each vector used once.
pub(super) fn assign(vectors: &Matrix<f64>) -> Vec<usize> {
    let size = vectors.rows();
    let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(size * size);
    for state in 0..size {
        for vector in 0..size {
            pairs.push((vectors.get(state, vector).powi(2), state, vector));
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut out = vec![usize::MAX; size];
    let mut used = vec![false; size];
    for (_, state, vector) in pairs {
        if out[state] == usize::MAX && !used[vector] {
            out[state] = vector;
            used[vector] = true;
        }
    }
    out
}

/// Every coupling within the window.
pub(super) fn candidates(field: &QuarticForceField, settings: &Settings) -> Vec<Candidate> {
    let w = field.harmonic();
    let m = field.modes();
    let mut found = Vec::new();
    for i in 0..m {
        for j in i..m {
            for k in 0..m {
                if k == i || k == j {
                    continue;
                }
                let phi = field.cubic(i, j, k);
                if phi == 0.0 {
                    continue;
                }
                let detuning = w[i] + w[j] - w[k];
                if detuning.abs() > settings.max_detuning {
                    continue;
                }
                let (kind, coupling) = if i == j {
                    (ResonanceKind::Overtone, phi / 4.0)
                } else {
                    (
                        ResonanceKind::Combination,
                        phi / (2.0 * std::f64::consts::SQRT_2),
                    )
                };
                let two_level_error = (coupling.powi(4) / detuning.powi(3)).abs();
                found.push(Candidate {
                    kind,
                    modes: [i, j, k],
                    detuning,
                    force_constant: phi,
                    coupling,
                    two_level_error,
                    treated: two_level_error >= settings.two_level_threshold,
                });
            }
        }
    }
    found
}

/// The anharmonic constants of [`super::vpt2`], written in the same order of
/// operations, with every denominator `ω_a + ω_b − ω_c` whose sorted
/// `[a, b, c]` is `removed` left out.
pub(super) fn constants(
    ctx: &Ctx,
    field: &QuarticForceField,
    removed: &dyn Fn([usize; 3]) -> bool,
) -> Result<Matrix<f64>> {
    let w = field.harmonic();
    let m = field.modes();
    let key = |a: usize, b: usize, c: usize| [a.min(b), a.max(b), c];
    let mut x = Matrix::zeros(m, m);
    for i in 0..m {
        ctx.check_cancelled()?;
        let mut diagonal = field.quartic(i, i, i, i) / 16.0;
        for k in 0..m {
            let phi = field.cubic(i, i, k);
            if phi == 0.0 {
                continue;
            }
            let mut bracket = 2.0 / w[k] + 0.5 / (2.0 * w[i] + w[k]);
            if !removed(key(i, i, k)) {
                bracket -= 0.5 / (2.0 * w[i] - w[k]);
            }
            diagonal -= phi * phi * bracket / 16.0;
        }
        x.set(i, i, diagonal);
        for j in (i + 1)..m {
            let mut value = field.quartic(i, i, j, j) / 4.0;
            for k in 0..m {
                value -= field.cubic(i, i, k) * field.cubic(j, j, k) / (4.0 * w[k]);
                let phi = field.cubic(i, j, k);
                if phi == 0.0 {
                    continue;
                }
                let mut bracket = 1.0 / (w[i] + w[j] + w[k]);
                if !removed(key(i, j, k)) {
                    bracket -= 1.0 / (w[i] + w[j] - w[k]);
                }
                if !removed(key(i, k, j)) {
                    bracket += 1.0 / (w[i] - w[j] + w[k]);
                }
                if !removed(key(j, k, i)) {
                    bracket += 1.0 / (w[j] - w[i] + w[k]);
                }
                value -= phi * phi * bracket / 8.0;
            }
            x.set(i, j, value);
            x.set(j, i, value);
        }
    }
    Ok(x)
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

    /// With nothing removed the constants are `vpt2`'s bit for bit, and the
    /// fundamentals its fundamentals.
    #[test]
    fn flagging_only_reproduces_vpt2_bit_for_bit() {
        let ctx = Ctx::new();
        let field = dyad();
        let plain = vpt2::run(&ctx, &field, &vpt2::Settings::default()).unwrap();
        let settings = Settings {
            treatment: Treatment::Flag,
            ..Settings::default()
        };
        let flagged = run(&ctx, &field, &settings).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    flagged.anharmonic_constants.get(i, j).to_bits(),
                    plain.anharmonic_constants.get(i, j).to_bits()
                );
            }
            assert!((flagged.fundamentals[i].energy - plain.fundamentals[i]).abs() < 1e-9);
        }
        assert_eq!(
            flagged.zero_point_energy.to_bits(),
            plain.zero_point_energy.to_bits()
        );
        assert!(
            flagged
                .candidates
                .iter()
                .any(|c| c.modes == [0, 0, 1] && c.treated)
        );
    }

    /// Removing the overtone denominator takes exactly the second-order
    /// shifts `W²/(E_k − E_2i)` out of the fundamental of `k` and
    /// `W²/(E_2i − E_k)` out of the overtone, and leaves the fundamental of
    /// `i` untouched.
    #[test]
    fn deperturbation_removes_exactly_the_resonant_second_order_shift() {
        let ctx = Ctx::new();
        let field = QuarticForceField::new(&[1000.0, 2010.0], &[([0, 0, 1], 40.0)], &[]).unwrap();
        let plain = run(
            &ctx,
            &field,
            &Settings {
                treatment: Treatment::Flag,
                ..Settings::default()
            },
        )
        .unwrap();
        let removed = run(
            &ctx,
            &field,
            &Settings {
                treatment: Treatment::Deperturbed,
                ..Settings::default()
            },
        )
        .unwrap();
        let w2 = (40.0_f64 / 4.0).powi(2);
        let delta = 2.0 * 1000.0 - 2010.0;
        let shift = plain.fundamentals[1].energy - removed.fundamentals[1].energy;
        assert!((shift + w2 / delta).abs() < 1e-10, "{shift}");
        assert!((plain.fundamentals[0].energy - removed.fundamentals[0].energy).abs() < 1e-10);
        let overtone = [2, 0];
        let lifted = plain.term_value(&overtone).unwrap() - removed.term_value(&overtone).unwrap();
        assert!((lifted - w2 / delta).abs() < 1e-10, "{lifted}");
    }

    #[test]
    fn invalid_settings_degenerate_modes_and_untreated_exact_resonances_are_refused() {
        let ctx = Ctx::new();
        let fine = QuarticForceField::new(&[1000.0, 2100.0], &[], &[]).unwrap();
        for window in [0.0, -1.0, f64::NAN] {
            let settings = Settings {
                max_detuning: window,
                ..Settings::default()
            };
            assert!(run(&ctx, &fine, &settings).is_err());
        }
        for threshold in [-1.0, f64::INFINITY] {
            let settings = Settings {
                two_level_threshold: threshold,
                ..Settings::default()
            };
            assert!(run(&ctx, &fine, &settings).is_err());
        }
        let degenerate = QuarticForceField::new(&[1000.0, 1000.0], &[], &[]).unwrap();
        assert!(matches!(
            run(&ctx, &degenerate, &Settings::default()),
            Err(qemicore_common::QError::Unsupported { .. })
        ));
        let exact = QuarticForceField::new(&[1000.0, 2000.0], &[([0, 0, 1], 10.0)], &[]).unwrap();
        let flag = Settings {
            treatment: Treatment::Flag,
            ..Settings::default()
        };
        assert!(matches!(
            run(&ctx, &exact, &flag),
            Err(qemicore_common::QError::Numeric { .. })
        ));
        // Treated, the exact resonance is a dyad: the 2 × 2 of the two
        // deperturbed term values coupled by W = φ/4.
        let treated = run(&ctx, &exact, &Settings::default()).unwrap();
        let level = &treated.fundamentals[1];
        assert_eq!(level.polyad, vec![vec![0, 1], vec![2, 0]]);
        let (a, b) = (
            treated.term_value(&[0, 1]).unwrap(),
            treated.term_value(&[2, 0]).unwrap(),
        );
        let half = (0.25 * (a - b).powi(2) + 2.5_f64.powi(2)).sqrt();
        let overtone = treated.level(&ctx, &[2, 0]).unwrap();
        let (low, high) = (
            level.energy.min(overtone.energy),
            level.energy.max(overtone.energy),
        );
        assert!((low - (0.5 * (a + b) - half)).abs() < 1e-9);
        assert!((high - (0.5 * (a + b) + half)).abs() < 1e-9);
        assert!((level.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(level.weights.iter().all(|w| *w > 0.4));
        ctx.cancel_token().cancel();
        assert!(run(&ctx, &fine, &Settings::default()).is_err());
    }
}
