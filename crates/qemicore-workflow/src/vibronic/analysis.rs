//! The vibronic step: two stored harmonic analyses in, the Duschinsky
//! relation and the Franck–Condon progression out.
//!
//! Nothing here computes a structure, an energy or a Hessian. The two
//! frequency steps have already run as ordinary jobs; this module reads
//! their stored normal modes back into the library's types and hands them
//! to [`qemicore_opt::anharmonic::duschinsky::run`], which aligns the two
//! minima (mass-weighted Eckart superposition), builds `J = L′ᵀL` and
//! `K = L′ᵀM^{1/2}(R − R′)`, and computes the Huang–Rhys factors, the
//! reorganisation energies and the Franck–Condon factors from the initial
//! state's vibrationless level. What is added is the bookkeeping a band
//! needs and the library does not own: the 0–0 energy from the two jobs'
//! energies and zero-point energies, the line positions, and an optional
//! broadened envelope that is presentation and says so.
//!
//! # What is refused here, before the library is called
//!
//! - A state whose Hessian has an imaginary mode: its optimisation did not
//!   find a minimum, and a saddle has no vibrational ground state.
//! - States with different numbers of vibrational modes — a linear
//!   structure in one and a bent one in the other. The rotation is defined
//!   between spaces of equal dimension.
//! - A frequency result without its normal modes (a result written before
//!   they were stored), and two analyses that used different masses.
//!
//! The library then refuses what it refuses — different atoms, masses that
//! do not normalise the modes, more modes or final levels than its
//! ceilings — and a relation whose `J` is further from orthogonal than the
//! request allows, which is measured again with no ceiling so the report
//! can state the defect it refused.

use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::graph::{
    VibronicAnalysis, VibronicEnvelope, VibronicLine, VibronicOrigin,
};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, NormalModesBlock};
use qemicore_common::units::{ELECTRON_MASSES_PER_U, HARTREE_PER_EV, WAVENUMBERS_PER_HARTREE};
use qemicore_common::{QError, Result};
use qemicore_opt::anharmonic::duschinsky;
use qemicore_opt::vibrations::{NormalMode, Vibrations};

/// The fraction of the band, `Σ` of the listed factors, below which the
/// progression is reported as not holding the band.
pub const CAPTURE_FLOOR: f64 = 0.99;

/// The orthogonality defect above which the relation is reported as an
/// approximation worth naming, still under the refusal ceiling.
pub const DEFECT_NOTICE: f64 = 1e-3;

/// Most points of a broadened envelope.
pub const MAX_ENVELOPE_POINTS: usize = 8192;

/// Envelope grid points per full width at half maximum.
pub const POINTS_PER_WIDTH: f64 = 8.0;

/// How far the envelope runs past the first and the last line, in widths.
pub const ENVELOPE_MARGIN: f64 = 4.0;

/// The warning when the ceiling on quanta holds too little of the band.
pub const UNCAPTURED: &str = "VIBRONIC_BAND_UNCAPTURED";

/// The warning when `J` is measurably not orthogonal.
pub const NOT_ORTHOGONAL: &str = "VIBRONIC_DUSCHINSKY_NOT_ORTHOGONAL";

/// What every profile leaves out, in the order the report lists it.
pub const OMITTED: [&str; 6] = [
    "transitions from vibrationally excited initial levels (hot bands): the initial state is in \
     its vibrationless level, a 0 K profile",
    "the coordinate dependence of the electronic transition moment (Herzberg–Teller): each line \
     is weighted by its Franck–Condon factor alone, under one constant electronic factor",
    "the electronic factor itself — the photoionisation cross-section or the transition moment — \
     so intensities are relative within the band",
    "anharmonicity of either surface: both are harmonic about their own minimum",
    "axis switching beyond zeroth order: J is used as if orthogonal, an approximation of the size \
     of its orthogonality defect",
    "rotational structure",
];

/// One state as the step reads it: the frequency job and its result.
#[derive(Debug, Clone, Copy)]
pub struct State<'a> {
    /// `initial` or `final`.
    pub role: &'a str,
    /// The frequency job as it ran.
    pub job: &'a JobSpec,
    /// Its result.
    pub result: &'a CalcResult,
}

/// Controls of the vibronic step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest total number of quanta in a final level.
    pub max_quanta: usize,
    /// Largest `max |JJᵀ − 1|` accepted.
    pub max_orthogonality_defect: f64,
    /// Full width at half maximum of the Gaussian envelope, in cm⁻¹.
    pub broadening_fwhm: Option<f64>,
}

impl Default for Settings {
    fn default() -> Self {
        let library = duschinsky::Settings::default();
        Self {
            max_quanta: library.max_quanta,
            max_orthogonality_defect: library.max_orthogonality_defect,
            broadening_fwhm: None,
        }
    }
}

/// What the step found.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// The relation, with the warnings on it.
    Found {
        /// The analysis.
        analysis: Box<VibronicAnalysis>,
        /// Its warnings.
        warnings: Vec<Warning>,
    },
    /// The relation was refused for its orthogonality defect, which was
    /// measured again with no ceiling.
    NotOrthogonal {
        /// `max |JJᵀ − 1|`.
        defect: f64,
        /// The library's refusal.
        error: QError,
    },
}

/// One state's harmonic analysis in the library's types, with the structure
/// it was taken at and the masses it used.
pub struct Harmonic {
    /// The structure of the frequency job.
    pub molecule: qemicore_mol::Molecule,
    /// Its normal modes and wavenumbers.
    pub vibrations: Vibrations,
    /// The masses, in u, the analysis used.
    pub masses_u: Vec<f64>,
    /// Total electronic energy, in Hartree.
    pub energy: f64,
}

fn invalid(field: String, message: String) -> QError {
    QError::InvalidInput { field, message }
}

/// The stored frequency block of a state, its imaginary modes refused.
fn modes_of<'a>(state: &State<'a>) -> Result<(&'a [f64], &'a NormalModesBlock, f64, &'a [f64])> {
    let field = format!("vibronic.{}", state.role);
    let (wavenumbers, modes, imaginary, zero_point, rigid) =
        match (&state.result.freq, &state.result.freq_analytic) {
            (Some(block), _) => (
                block.wavenumbers.as_slice(),
                block.normal_modes.as_ref(),
                block.imaginary,
                block.zero_point_energy,
                block.rigid.as_slice(),
            ),
            (None, Some(block)) => (
                block.wavenumbers.as_slice(),
                Some(&block.normal_modes),
                block.imaginary,
                block.zero_point_energy,
                block.rigid.as_slice(),
            ),
            (None, None) => {
                return Err(QError::Internal {
                    location: "vibronic::analysis".into(),
                    message: format!("the {} frequency step has no frequencies", state.role),
                });
            }
        };
    if imaginary > 0 {
        return Err(invalid(
            field,
            format!(
                "the {} state's Hessian has {imaginary} imaginary mode{} (lowest {:.1} cm⁻¹): its \
                 optimisation did not find a minimum, and a structure that is not a minimum has \
                 no vibrational ground state to start or end a band in",
                state.role,
                if imaginary == 1 { "" } else { "s" },
                wavenumbers.first().copied().unwrap_or(f64::NAN)
            ),
        ));
    }
    let modes = modes.ok_or_else(|| {
        invalid(
            field,
            format!(
                "the {} frequency result carries no normal modes — it was stored before modes \
                 were — and the relation is built from the modes",
                state.role
            ),
        )
    })?;
    Ok((wavenumbers, modes, zero_point, rigid))
}

/// One state's stored harmonic analysis, read back into the library's
/// types: the wavenumbers and modes as stored, each mode's reduced mass
/// converted from u to electron masses.
///
/// # Errors
/// [`QError::InvalidInput`] for imaginary modes or a result without modes,
/// and whatever the frequency job's structure fails to parse with.
pub fn harmonic(state: &State<'_>) -> Result<Harmonic> {
    let (wavenumbers, modes, zero_point_energy, rigid) = modes_of(state)?;
    let molecule = crate::settings::molecule_of(state.job)?;
    let normal_modes = modes
        .modes
        .iter()
        .map(|mode| NormalMode {
            displacements: mode.displacements.clone(),
            reduced_mass: mode.reduced_mass_u * ELECTRON_MASSES_PER_U,
        })
        .collect();
    Ok(Harmonic {
        molecule,
        vibrations: Vibrations {
            wavenumbers: wavenumbers.to_vec(),
            normal_modes,
            imaginary: 0,
            rigid: rigid.to_vec(),
            zero_point_energy,
        },
        masses_u: modes.masses_u.clone(),
        energy: state.result.energy.total,
    })
}

/// The Duschinsky relation between two stored states and its progression.
///
/// # Errors
/// [`QError::InvalidInput`] for an imaginary mode at either minimum, a
/// result without modes, two analyses with different masses, settings out
/// of range, and whatever [`duschinsky::run`] refuses with other than the
/// orthogonality ceiling, which is an [`Outcome::NotOrthogonal`];
/// [`QError::Unsupported`] for two states with different numbers of modes;
/// cancellation and memory refusal from the context.
pub fn run(
    ctx: &Ctx,
    initial: &State<'_>,
    final_state: &State<'_>,
    settings: &Settings,
) -> Result<Outcome> {
    ctx.check_cancelled()?;
    let first = harmonic(initial)?;
    let second = harmonic(final_state)?;
    let (m, n) = (
        first.vibrations.wavenumbers.len(),
        second.vibrations.wavenumbers.len(),
    );
    if m != n {
        return Err(QError::Unsupported {
            what: format!(
                "a Duschinsky relation between a state with {m} vibrational modes and one with {n}"
            ),
            hint: Some(
                "one minimum is linear and the other is not, so the two vibrational spaces have \
                 different dimensions and no rotation maps one onto the other"
                    .into(),
            ),
        });
    }
    if first.masses_u.len() != second.masses_u.len()
        || first
            .masses_u
            .iter()
            .zip(&second.masses_u)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(invalid(
            "vibronic".into(),
            "the two frequency steps used different nuclear masses; the relation compares modes \
             in one mass-weighted space"
                .into(),
        ));
    }
    let library = duschinsky::Settings {
        max_quanta: settings.max_quanta,
        max_orthogonality_defect: settings.max_orthogonality_defect,
    };
    let states = (
        duschinsky::State {
            molecule: &first.molecule,
            vibrations: &first.vibrations,
        },
        duschinsky::State {
            molecule: &second.molecule,
            vibrations: &second.vibrations,
        },
    );
    let found = match duschinsky::run(ctx, &states.0, &states.1, Some(&first.masses_u), &library) {
        Ok(found) => found,
        Err(QError::InvalidInput { field, message }) if field == "duschinsky.rotation" => {
            let measured = duschinsky::run(
                ctx,
                &states.0,
                &states.1,
                Some(&first.masses_u),
                &duschinsky::Settings {
                    max_quanta: 0,
                    max_orthogonality_defect: f64::MAX,
                },
            )?;
            return Ok(Outcome::NotOrthogonal {
                defect: measured.orthogonality_defect,
                error: QError::InvalidInput { field, message },
            });
        }
        Err(error) => return Err(error),
    };
    let origin = origin(&first, &second);
    let envelope = settings
        .broadening_fwhm
        .map(|fwhm| envelope(ctx, &found.franck_condon.transitions, fwhm))
        .transpose()?;
    Ok(Outcome::Found {
        warnings: warnings(&found, settings),
        analysis: Box::new(assemble(&found, origin, envelope, settings)),
    })
}

/// The report's form of the library's relation.
fn assemble(
    found: &duschinsky::Duschinsky,
    origin: VibronicOrigin,
    envelope: Option<VibronicEnvelope>,
    settings: &Settings,
) -> VibronicAnalysis {
    let modes = found.rotation.rows();
    VibronicAnalysis {
        modes,
        rotation: (0..modes)
            .map(|f| (0..modes).map(|i| found.rotation.get(f, i)).collect())
            .collect(),
        displacement: found.displacement.clone(),
        dimensionless_displacement: found.dimensionless_displacement.clone(),
        huang_rhys: found.huang_rhys.clone(),
        reorganisation_final_cm1: found.reorganisation_final,
        reorganisation_initial_cm1: found.reorganisation_initial,
        orthogonality_defect: found.orthogonality_defect,
        max_orthogonality_defect: settings.max_orthogonality_defect,
        eckart_residual: found.eckart_residual,
        unprojected_displacement: found.unprojected_displacement,
        frame_rotation: found.frame_rotation,
        max_quanta: settings.max_quanta,
        overlap_00: found.franck_condon.overlap_00,
        captured: found.franck_condon.captured,
        progression: found
            .franck_condon
            .transitions
            .iter()
            .map(|line| VibronicLine {
                quanta: line.quanta.clone(),
                factor: line.factor,
                offset_cm1: line.energy,
                position_ev: origin.zero_zero_ev
                    + line.energy / WAVENUMBERS_PER_HARTREE / HARTREE_PER_EV,
            })
            .collect(),
        origin,
        envelope,
        omitted: OMITTED.iter().map(|s| (*s).to_owned()).collect(),
    }
}

/// The 0–0 energy from the two jobs' energies and zero-point energies.
fn origin(initial: &Harmonic, final_state: &Harmonic) -> VibronicOrigin {
    let electronic = final_state.energy - initial.energy;
    let zero_point_change =
        final_state.vibrations.zero_point_energy - initial.vibrations.zero_point_energy;
    let zero_zero = electronic + zero_point_change;
    VibronicOrigin {
        electronic,
        electronic_ev: electronic / HARTREE_PER_EV,
        zero_point_change,
        zero_zero,
        zero_zero_ev: zero_zero / HARTREE_PER_EV,
        zero_zero_cm1: zero_zero * WAVENUMBERS_PER_HARTREE,
    }
}

fn warnings(found: &duschinsky::Duschinsky, settings: &Settings) -> Vec<Warning> {
    let warn = |code: &str, message: String| Warning {
        code: code.to_owned(),
        severity: Severity::Warning,
        stage: "vibronic".to_owned(),
        message,
    };
    let mut out = Vec::new();
    if found.franck_condon.captured < CAPTURE_FLOOR {
        out.push(warn(
            UNCAPTURED,
            format!(
                "the {} final levels with at most {} quanta hold {:.4} of the band (the factors \
                 sum to one over all levels): the progression is cut short and its tail is \
                 missing. Raise vibronic.max_quanta",
                found.franck_condon.transitions.len(),
                settings.max_quanta,
                found.franck_condon.captured
            ),
        ));
    }
    if found.orthogonality_defect > DEFECT_NOTICE {
        out.push(warn(
            NOT_ORTHOGONAL,
            format!(
                "J departs from orthogonality by {:.3e} (ceiling {:.3e}): the two states' \
                 vibrational spaces differ beyond a rigid rotation, and the factors treat J as \
                 orthogonal, an approximation of that size",
                found.orthogonality_defect, settings.max_orthogonality_defect
            ),
        ));
    }
    out
}

/// A unit-area Gaussian of the stated width over each line, times its
/// factor, on a grid of [`POINTS_PER_WIDTH`] points per width — coarser
/// when that would pass [`MAX_ENVELOPE_POINTS`], and the step says which.
fn envelope(ctx: &Ctx, lines: &[duschinsky::Transition], fwhm: f64) -> Result<VibronicEnvelope> {
    let (low, high) = lines.iter().fold((0.0_f64, 0.0_f64), |(lo, hi), line| {
        (lo.min(line.energy), hi.max(line.energy))
    });
    let start = low - ENVELOPE_MARGIN * fwhm;
    let span = high + ENVELOPE_MARGIN * fwhm - start;
    let step = (fwhm / POINTS_PER_WIDTH).max(span / (MAX_ENVELOPE_POINTS - 1) as f64);
    let sigma = fwhm / (8.0 * std::f64::consts::LN_2).sqrt();
    let norm = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
    let mut intensity = Vec::new();
    // The step makes `span / step` at most MAX_ENVELOPE_POINTS - 1; the cap
    // only guards against rounding at the last point.
    for k in 0..MAX_ENVELOPE_POINTS {
        let x = start + k as f64 * step;
        if x > start + span {
            break;
        }
        if k % 1024 == 0 {
            ctx.check_cancelled()?;
        }
        let mut sum = 0.0;
        for line in lines {
            let u = (x - line.energy) / sigma;
            sum += line.factor * norm * (-0.5 * u * u).exp();
        }
        intensity.push(sum);
    }
    Ok(VibronicEnvelope {
        shape: "gaussian".to_owned(),
        fwhm_cm1: fwhm,
        start_cm1: start,
        step_cm1: step,
        intensity,
        label: format!(
            "Presentation only: each stick widened into a unit-area Gaussian of {fwhm} cm⁻¹ full \
             width at half maximum, a width chosen by the caller and not computed. The sticks are \
             the result."
        ),
    })
}
