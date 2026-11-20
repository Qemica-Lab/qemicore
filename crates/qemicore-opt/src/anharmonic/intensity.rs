//! Anharmonic infrared intensities: second-order transition moments on the
//! resonance-treated levels of [`super::resonance`].
//!
//! # The transition moment
//!
//! The dipole surface of [`super::dipole`] is ordered like the potential:
//! `Σ μ_i q_i` is zeroth order, `½ Σ μ_ij q_i q_j` first and
//! `(1/6) Σ μ_ijk q_i q_j q_k` second, beside a zeroth-order harmonic
//! Hamiltonian with the cubic terms first order and the quartic second. Each
//! vibrational state is taken through second order in Rayleigh–Schrödinger
//! perturbation theory (`super::sparse::perturbed`) and
//!
//! ```text
//! M(0 → n) = Σ_{a+b+c ≤ 2} ⟨ψ₀⁽ᵃ⁾| μ⁽ᵇ⁾ |ψ_n⁽ᶜ⁾⟩
//! ```
//!
//! is collected exactly through second order. This is the quantity the
//! closed-form VPT2 intensity formulas of Bloino and Barone expand; here it
//! is evaluated as a sum over the states the operators reach, so the same
//! code serves fundamentals, overtones, two- and three-quanta combinations,
//! and any deperturbation, without a transcribed formula per case.
//!
//! # Resonances
//!
//! - Under [`Treatment::Flag`] nothing is removed: plain VPT2, whose
//!   intensities blow up next to a resonance (the forty-fold ethylene band of
//!   Yang et al.).
//! - Under [`Treatment::Deperturbed`] every wavefunction term whose
//!   denominator joins two states related by a treated Fermi or
//!   Darling–Dennison pattern is left out (DVPT2).
//! - Under [`Treatment::Variational`] the deperturbed moments of a polyad's
//!   states are combined with the polyad eigenvector,
//!   `M(0 → n) = Σ_s c_s M_s`, which restores the removed coupling exactly
//!   within the polyad (GVPT2).
//!
//! # Intensity
//!
//! The integrated absorption of a band at `ν̃` is
//! `I = 2 K ν̃ |M|²` with `ν̃` in Hartree and `K` =
//! [`qemicore_common::units::KM_MOL_PER_AU_IR`], the constant of the harmonic
//! intensity `K |∂μ/∂Q|²` of [`crate::vibrations::infrared`]. In the harmonic
//! limit `M = μ_i/√2`, `ν̃ = ω_i`, and since `q_i = √ω_i Q_i` the two coincide
//! exactly; the tests hold that.
//!
//! # What is not here
//!
//! Electrical anharmonicity beyond the third derivative, Coriolis terms, and
//! μ_ijk with three distinct indices unless the force field was differenced
//! with three-mode corners (they enter only `1+1+1` bands; the result counts
//! them). Continuum solvation can corrupt the third property derivatives badly
//! enough to change signs in related spectroscopies (Yang et al., 2025), so a
//! run flagged as solvated carries that caveat.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{KM_MOL_PER_AU_IR, WAVENUMBERS_PER_HARTREE};

use super::dipole::DipoleSurface;
use super::gvpt2::Treatment;
use super::resonance::Resonances;
use super::sparse::{self, Config, Perturbed, Term};
use super::{OmittedTerm, invalid, numeric};

/// Default largest number of quanta of a band: fundamentals, overtones and
/// two-quanta combinations.
pub const DEFAULT_MAX_QUANTA: usize = 2;

/// Largest number of quanta accepted.
pub const MAX_QUANTA: usize = 3;

/// Largest number of bands computed.
pub const MAX_BANDS: usize = 20_000;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Largest total quanta of a reported band, `1..=`[`MAX_QUANTA`].
    pub max_quanta: usize,
    /// The dipoles came from a continuum-solvation model; the result then
    /// carries the caveat on third property derivatives.
    pub continuum_solvent: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_quanta: DEFAULT_MAX_QUANTA,
            continuum_solvent: false,
        }
    }
}

/// One band from the vibrationless ground state.
#[derive(Debug, Clone, PartialEq)]
pub struct Band {
    /// Quanta of the upper state's label.
    pub quanta: Vec<usize>,
    /// Band origin, cm⁻¹: the level's energy above the ground state.
    pub energy: f64,
    /// `Σ n_i ω_i`, cm⁻¹.
    pub harmonic_energy: f64,
    /// `⟨0|μ|n⟩` through second order, e·bohr.
    pub transition_moment: [f64; 3],
    /// Integrated absorption, km/mol.
    pub intensity: f64,
    /// Double-harmonic intensity `K ω_i |μ_i|²`, km/mol, for a fundamental;
    /// `None` for an overtone or combination, whose harmonic intensity is
    /// zero by construction.
    pub harmonic_intensity: Option<f64>,
    /// The polyad states and the weights of the level's eigenvector on them.
    pub polyad: Vec<Vec<usize>>,
    /// Weights, same order.
    pub weights: Vec<f64>,
}

/// An anharmonic infrared spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// Every band with `1..=max_quanta` quanta, by total quanta, then in
    /// descending lexicographic order of quanta (fundamentals in mode
    /// order).
    pub bands: Vec<Band>,
    /// The resonance treatment the levels and moments used.
    pub treatment: Treatment,
    /// Dipole third derivatives with three distinct indices that were not
    /// determined (zero in the moments).
    pub omitted_three_distinct: usize,
    /// Statements a reader must see beside the numbers.
    pub caveats: Vec<String>,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
}

impl Spectrum {
    /// The band with `quanta`, if computed.
    #[must_use]
    pub fn band(&self, quanta: &[usize]) -> Option<&Band> {
        self.bands.iter().find(|b| b.quanta == quanta)
    }
}

/// The dipole operator as monomials by perturbation order, per component.
pub(crate) fn dipole_terms(dipole: &DipoleSurface) -> [[Vec<Term>; 3]; 3] {
    let mut out: [[Vec<Term>; 3]; 3] = Default::default();
    for (component, orders) in out.iter_mut().enumerate() {
        for (i, value) in dipole.first().iter().enumerate() {
            if value[component] != 0.0 {
                orders[0].push(sparse::term_of(&[i], value[component]));
            }
        }
        for ([i, j], value) in dipole.second_terms() {
            if value[component] != 0.0 {
                orders[1].push(sparse::term_of(&[i, j], value[component]));
            }
        }
        for ([i, j, k], value) in dipole.third_terms() {
            if value[component] != 0.0 {
                orders[2].push(sparse::term_of(&[i, j, k], value[component]));
            }
        }
    }
    out
}

/// Anharmonic IR intensities of every band up to `settings.max_quanta`, on
/// the levels of `resonances`, which must have been computed from the same
/// force field the dipole surface belongs to.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for `max_quanta` outside
///   `1..=`[`MAX_QUANTA`], a dipole surface over a different number of modes,
///   or more than [`MAX_BANDS`] bands.
/// - [`qemicore_common::QError::Numeric`] for a zeroth-order degeneracy that
///   is not a treated resonance, or a non-finite intensity.
/// - The level errors of [`Resonances::level`], and cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "validation, the cached perturbed states and the per-band assembly share their state"
)]
pub fn run(
    ctx: &Ctx,
    dipole: &DipoleSurface,
    resonances: &Resonances,
    settings: &Settings,
) -> Result<Spectrum> {
    ctx.check_cancelled()?;
    let m = resonances.harmonic.len();
    if dipole.modes() != m {
        return Err(invalid(
            "intensity.dipole",
            format!(
                "a dipole surface over {} modes for a force field over {m}",
                dipole.modes()
            ),
        ));
    }
    if !(1..=MAX_QUANTA).contains(&settings.max_quanta) {
        return Err(invalid(
            "intensity.max_quanta",
            format!("expected 1..={MAX_QUANTA}, got {}", settings.max_quanta),
        ));
    }
    let mut targets = Vec::new();
    for total in 1..=settings.max_quanta {
        compositions(m, total, &mut vec![0; m], 0, &mut targets);
        if targets.len() > MAX_BANDS {
            return Err(invalid(
                "intensity.max_quanta",
                format!("more than {MAX_BANDS} bands; lower the quanta"),
            ));
        }
    }
    let stage = ctx.stage("anharmonic_intensity");
    let ctx = &*stage;
    let operator = dipole_terms(dipole);
    let potential = resonances.potential();
    let resonant = |a: &[u8], b: &[u8]| resonances.resonant(&sparse::quanta(a), &sparse::quanta(b));
    let ground = sparse::perturbed(potential, &vec![0_u8; m], &resonant)?;
    let mut moments: BTreeMap<Config, [f64; 3]> = BTreeMap::new();
    let mut moment_of = |state: &[usize]| -> Result<[f64; 3]> {
        let key = sparse::config(state)?;
        if let Some(found) = moments.get(&key) {
            return Ok(*found);
        }
        let upper: Perturbed = sparse::perturbed(potential, &key, &resonant)?;
        let value: [f64; 3] = std::array::from_fn(|a| {
            let [o0, o1, o2] = &operator[a];
            sparse::transition_element([o0, o1, o2], &ground, &upper)
        });
        moments.insert(key, value);
        Ok(value)
    };
    let mut bands = Vec::with_capacity(targets.len());
    for quanta in targets {
        ctx.check_cancelled()?;
        let level = resonances.level(ctx, &quanta)?;
        let mut moment = [0.0; 3];
        for (state, c) in level.polyad.iter().zip(&level.coefficients) {
            let part = moment_of(state)?;
            for a in 0..3 {
                moment[a] += c * part[a];
            }
        }
        let squared: f64 = moment.iter().map(|v| v * v).sum();
        let intensity = 2.0 * KM_MOL_PER_AU_IR * (level.energy / WAVENUMBERS_PER_HARTREE) * squared;
        let excited: Vec<usize> = (0..m).filter(|i| quanta[*i] > 0).collect();
        let harmonic_intensity = match excited.as_slice() {
            [i] if quanta[*i] == 1 => {
                let mu = dipole.first()[*i];
                Some(
                    KM_MOL_PER_AU_IR
                        * (resonances.harmonic[*i] / WAVENUMBERS_PER_HARTREE)
                        * mu.iter().map(|v| v * v).sum::<f64>(),
                )
            }
            _ => None,
        };
        if !intensity.is_finite() || moment.iter().any(|v| !v.is_finite()) {
            return Err(numeric(
                "anharmonic intensity",
                format!("non-finite transition moment for {quanta:?}"),
            ));
        }
        let harmonic_energy = quanta
            .iter()
            .zip(&resonances.harmonic)
            .map(|(n, w)| *n as f64 * w)
            .sum();
        bands.push(Band {
            energy: level.energy,
            harmonic_energy,
            transition_moment: moment,
            intensity,
            harmonic_intensity,
            polyad: level.polyad,
            weights: level.weights,
            quanta,
        });
    }
    let mut caveats = Vec::new();
    if settings.continuum_solvent {
        caveats.push(
            "dipoles from a continuum-solvation model: third property derivatives under PCM can \
             be corrupted badly enough to change band signs in related spectroscopies (Yang et \
             al., JCTC 2025); treat anharmonic intensities as qualitative"
                .to_owned(),
        );
    }
    if settings.max_quanta >= 3 && dipole.omitted_three_distinct() > 0 {
        caveats.push(format!(
            "{} dipole third derivatives with three distinct indices were not determined; \
             1+1+1 combination intensities lack their electrical-anharmonicity term",
            dipole.omitted_three_distinct()
        ));
    }
    Ok(Spectrum {
        bands,
        treatment: resonances.treatment,
        omitted_three_distinct: dipole.omitted_three_distinct(),
        caveats,
        omitted: resonances.omitted.clone(),
    })
}

/// Every composition of `total` quanta over `modes` modes, lexicographically
/// descending in the first mode.
pub(crate) fn compositions(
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
    for quanta in (0..=total).rev() {
        current[mode] = quanta;
        compositions(modes, total - quanta, current, mode + 1, out);
    }
    current[mode] = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anharmonic::force_field::QuarticForceField;
    use crate::anharmonic::resonance;

    /// With no anharmonicity anywhere, every fundamental's intensity is the
    /// double-harmonic one and every overtone and combination is dark.
    #[test]
    fn the_harmonic_limit_is_the_double_harmonic_intensity() {
        let ctx = Ctx::new();
        let field = QuarticForceField::new(&[1600.0, 3700.0, 3800.0], &[], &[]).unwrap();
        let dipole = DipoleSurface::new(
            &[[0.0, 0.01, 0.0], [0.0, -0.02, 0.003], [0.015, 0.0, 0.0]],
            &[],
            &[],
        )
        .unwrap();
        let levels = resonance::run(&ctx, &field, &resonance::Settings::default()).unwrap();
        let spectrum = run(&ctx, &dipole, &levels, &Settings::default()).unwrap();
        assert_eq!(spectrum.bands.len(), 3 + 6);
        for band in &spectrum.bands {
            match band.harmonic_intensity {
                Some(harmonic) => {
                    assert!((band.intensity - harmonic).abs() < 1e-12 * harmonic.max(1.0));
                }
                None => assert!(band.intensity.abs() < 1e-20),
            }
        }
    }

    /// A pure electrical anharmonicity `μ_00` lights the overtone of mode 0:
    /// `⟨0|½μ_00 q_0²|2_0⟩ = ½μ_00/√2` from the ladder algebra.
    #[test]
    fn electrical_anharmonicity_lights_the_overtone() {
        let ctx = Ctx::new();
        let field = QuarticForceField::new(&[1000.0, 2500.0], &[], &[]).unwrap();
        let mu00 = 0.004;
        let dipole = DipoleSurface::new(
            &[[0.01, 0.0, 0.0], [0.0, 0.0, 0.0]],
            &[([0, 0], [mu00, 0.0, 0.0])],
            &[],
        )
        .unwrap();
        let levels = resonance::run(&ctx, &field, &resonance::Settings::default()).unwrap();
        let spectrum = run(&ctx, &dipole, &levels, &Settings::default()).unwrap();
        let overtone = spectrum.band(&[2, 0]).unwrap();
        let expected = 0.5 * mu00 * 0.5_f64.sqrt();
        assert!((overtone.transition_moment[0] - expected).abs() < 1e-15);
    }

    /// The moments are complete through second order: with the cubic
    /// constants and `μ_ij` scaled by `λ` and the quartic constants and
    /// `μ_ijk` by `λ²`, the difference from the variational moments of the
    /// same Hamiltonian (selected VCI at vanishing thresholds in a large
    /// basis) falls as `λ³`. A missing or mis-weighted second-order term —
    /// a wrong `½` or `⅙`, the normalisation, a cubic-cubic or a
    /// quartic wavefunction term — leaves an `O(λ²)` error and halves the
    /// ratio below.
    #[test]
    fn the_moments_are_exact_through_second_order() {
        use crate::anharmonic::{gvpt2, selected_vci, watson};
        let ctx = Ctx::new();
        let moments = |lambda: f64| -> Vec<(f64, f64)> {
            let l2 = lambda * lambda;
            let field = QuarticForceField::new(
                &[1000.0, 1730.0],
                &[
                    ([0, 0, 0], -70.0 * lambda),
                    ([0, 0, 1], 55.0 * lambda),
                    ([0, 1, 1], -40.0 * lambda),
                    ([1, 1, 1], -90.0 * lambda),
                ],
                &[
                    ([0, 0, 0, 0], 30.0 * l2),
                    ([0, 0, 1, 1], -20.0 * l2),
                    ([1, 1, 1, 1], 45.0 * l2),
                    ([0, 0, 0, 1], 12.0 * l2),
                ],
            )
            .unwrap();
            let dipole = DipoleSurface::new(
                &[[0.02, 0.0, 0.0], [-0.015, 0.0, 0.0]],
                &[
                    ([0, 0], [0.004 * lambda, 0.0, 0.0]),
                    ([0, 1], [-0.003 * lambda, 0.0, 0.0]),
                    ([1, 1], [0.005 * lambda, 0.0, 0.0]),
                ],
                &[
                    ([0, 0, 0], [0.002 * l2, 0.0, 0.0]),
                    ([0, 0, 1], [-0.001 * l2, 0.0, 0.0]),
                    ([0, 1, 1], [0.0015 * l2, 0.0, 0.0]),
                ],
            )
            .unwrap();
            let settings = resonance::Settings {
                fermi: gvpt2::Settings {
                    treatment: Treatment::Flag,
                    ..gvpt2::Settings::default()
                },
                ..resonance::Settings::default()
            };
            let levels = resonance::run(&ctx, &field, &settings).unwrap();
            let spectrum = run(&ctx, &dipole, &levels, &Settings::default()).unwrap();
            let h = watson::from_force_field(&field, &[18, 14]).unwrap();
            let exact = selected_vci::run(
                &ctx,
                &h,
                &selected_vci::Settings {
                    states: 8,
                    selection_threshold: 1e-12,
                    pt2_threshold: 1e-12,
                    ..selected_vci::Settings::default()
                },
            )
            .unwrap();
            [[1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]
                .iter()
                .map(|quanta| {
                    let ours = spectrum.band(quanta).unwrap().transition_moment[0];
                    let (state, weight) = exact.best_overlap(quanta).unwrap();
                    assert!(weight > 0.9, "{quanta:?}: {weight}");
                    let theirs = exact.transition_moment(&dipole, 0, state).unwrap()[0];
                    (ours.abs(), theirs.abs())
                })
                .collect()
        };
        let (large, small) = (moments(1.0), moments(0.5));
        for (band, ((a, b), (c, d))) in large.iter().zip(&small).enumerate() {
            let (coarse, fine) = ((a - b).abs(), (c - d).abs());
            println!("band {band}: |M| {a:.6e}/{b:.6e} at λ = 1, {c:.6e}/{d:.6e} at λ = 1/2");
            assert!(
                coarse / fine > 6.0,
                "band {band}: error {coarse:e} at λ = 1, {fine:e} at λ = 1/2"
            );
        }
    }
}
