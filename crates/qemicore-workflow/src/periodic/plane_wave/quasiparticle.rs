//! `task.prop = "gw"` on a plane-wave cell: one-shot G₀W₀ quasiparticle
//! energies of an insulating crystal ([`qemicore_wannier::gw`]). **Research
//! track**, labelled so in the capabilities and the result.
//!
//! The semilocal ground state of the job is run as for its energy; the
//! states of the full Γ-centred mesh `cell.gw.mesh` (default: the ground
//! state's mesh) are then solved non-self-consistently for `cell.gw.bands`
//! bands, and the band edges at the mesh points `cell.gw.kpoints` (default:
//! Γ) get their quasiparticle energies, with the dielectric cutoff
//! `cell.gw.cutoff_ha`, the analytic continuation of the molecular module
//! and the Madelung treatment of the `q → 0` exchange unless
//! `singularity = "spencer_alavi"` is named. Neither the band count nor the
//! dielectric cutoff has a default: both decide the answer, and no ladder is
//! run for the job.
//!
//! `cell.gw.bse` adds the static-screening Bethe–Salpeter equation
//! ([`qemicore_wannier::bse::run_with`]) on the same Bloch states, with the
//! job's quasiparticle levels (`Levels::Quasiparticles`: every level of the
//! window when G₀W₀ computed it, the mean corrections of the computed edges
//! otherwise): the optical (`q = 0`) excitons, the binding of the lowest
//! and the absorption onset, under `plane_wave.gw.bse`. The G₀W₀ numbers are
//! those of the job without it, to the bit. Finite exciton momentum and
//! dynamical screening are the engine's refusals.
//!
//! # What is refused
//!
//! By name, before anything runs: spin–orbit coupling and non-collinear
//! states (`cell.spin`), spin-polarised and smeared ground states (metals),
//! DFT+U, slabs, meta-GGA and hybrid starts, and `cell.gw` on any other
//! property. The engine's own refusals — a partially filled band met on the
//! mesh, a band count that cuts a multiplet, a dielectric cutoff above the
//! wavefunction cutoff — come back verbatim on a failed result.

use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::PlaneWaveSmearing,
        gw::{
            CellBseSpec, CellGwSpec, PlaneWaveAbsorption, PlaneWaveBse, PlaneWaveExciton,
            PlaneWaveGw, PlaneWaveQuasiparticle,
        },
    },
};
use qemicore_corr::gw::Solution;
use qemicore_pw::scf::Ground;
use qemicore_wannier::bse::{self, Kernel, LevelSource, Levels, SpectrumControls};
use qemicore_wannier::gw::{self, Controls, GwResult, Singularity, States};

use super::{Resolved, invalid, unsupported};

/// The property name.
pub(crate) const PROPERTY: &str = "gw";

/// The spellings of `cell.gw.singularity`.
pub(crate) const SINGULARITIES: [(&str, Singularity); 2] = [
    ("madelung", Singularity::Madelung),
    ("spencer_alavi", Singularity::SpencerAlavi),
];

/// The spellings of `cell.gw.bse.kernel`.
pub(crate) const KERNELS: [(&str, Kernel); 4] = [
    ("singlet", Kernel::Singlet),
    ("triplet", Kernel::Triplet),
    ("exchange_only", Kernel::ExchangeOnly),
    ("independent", Kernel::Independent),
];

/// Defaults of `cell.gw.bse`.
const BSE_STATES: usize = 5;
/// Fraction of its maximum at which an absorption onset is read (the
/// library test's).
const ONSET_FRACTION: f64 = 0.05;

/// The spellings of `cell.gw.solution`.
pub(crate) const SOLUTIONS: [(&str, Solution); 2] = [
    ("linearised", Solution::Linearised),
    ("iterative", Solution::Iterative),
];

/// Validate `cell.gw` against the property and the ground state, and write
/// it one way.
///
/// # Errors
/// `INVALID_INPUT` naming the member; `UNSUPPORTED` naming what a periodic
/// G0W0 run cannot start from.
#[allow(clippy::too_many_lines)] // One paragraph per member of the block.
pub(super) fn resolve(resolved: &mut Resolved) -> Result<()> {
    let prop = resolved.spec.task.prop.clone();
    let cell = resolved.cell();
    let block = match (&cell.gw, prop == PROPERTY) {
        (Some(_), false) => {
            return Err(invalid(
                "cell.gw",
                &format!(
                    "read only by task.prop = \"{PROPERTY}\" of a plane-wave cell job; on this job it would be accepted and discarded"
                ),
            ));
        }
        (None, true) => {
            return Err(invalid(
                "cell.gw",
                "task.prop = \"gw\" on a plane-wave cell needs cell.gw with bands and cutoff_ha (the dielectric cutoff); neither has a default, since both decide the answer",
            ));
        }
        (None, false) => return Ok(()),
        (Some(block), true) => (**block).clone(),
    };
    let plane_wave = resolved.block();
    let functional = resolved.spec.method.functional.as_str();
    let what = if cell.spin.is_some() {
        Some(if cell.spin_orbit == Some(true) {
            "spin-orbit coupling (cell.spin_orbit)"
        } else {
            "a non-collinear ground state (cell.spin)"
        })
    } else if plane_wave.spin.is_some_and(|s| s.polarised) {
        Some("a spin-polarised ground state")
    } else if plane_wave
        .occupations
        .is_some_and(|o| o.kind != PlaneWaveSmearing::Fixed)
    {
        Some("smeared occupations (a metal)")
    } else if plane_wave.hubbard.as_ref().is_some_and(|h| !h.is_empty()) {
        Some("a Hubbard term")
    } else if cell.periodic != [true; 3] {
        Some("a slab")
    } else if functional == super::resolve::SCAN {
        Some("a meta-GGA (SCAN) start")
    } else if super::resolve::is_hybrid(functional) {
        Some("a hybrid start")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(unsupported(
            &format!("periodic G0W0 (task.prop = \"gw\") with {what} on the plane-wave engine"),
            "periodic G0W0 starts from an unpolarised LDA or PBE ground state of a bulk insulator with fixed occupations and without DFT+U",
        ));
    }
    let mesh = block.mesh.unwrap_or(plane_wave.kmesh.divisions);
    super::resolve::mesh_points(mesh, "cell.gw.mesh")?;
    let points: usize = mesh.iter().map(|n| *n as usize).product();
    if block.bands == 0 || block.bands as usize >= qemicore_pw::davidson::MAX_BANDS {
        return Err(invalid(
            "cell.gw.bands",
            &format!(
                "between 1 and {} bands (one more is solved to keep multiplets whole)",
                qemicore_pw::davidson::MAX_BANDS - 1
            ),
        ));
    }
    if !(block.cutoff_ha.is_finite() && block.cutoff_ha > 0.0)
        || block.cutoff_ha > plane_wave.cutoff_ha
    {
        return Err(invalid(
            "cell.gw.cutoff_ha",
            "the dielectric cutoff must be positive and at most the wavefunction cutoff cell.plane_wave.cutoff_ha, in Hartree",
        ));
    }
    let kpoints = block.kpoints.clone().unwrap_or_else(|| vec![0]);
    if kpoints.is_empty()
        || 2 * kpoints.len() > gw::MAX_STATES
        || kpoints.iter().any(|&k| k >= points)
    {
        return Err(invalid(
            "cell.gw.kpoints",
            &format!(
                "between 1 and {} distinct indices into the full mesh of {points} points",
                gw::MAX_STATES / 2
            ),
        ));
    }
    let mut sorted = kpoints.clone();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() != kpoints.len() {
        return Err(invalid("cell.gw.kpoints", "a mesh point is named twice"));
    }
    let solution = spelling(
        "cell.gw.solution",
        block.solution.as_deref(),
        "linearised",
        &SOLUTIONS,
    )?;
    let singularity = spelling(
        "cell.gw.singularity",
        block.singularity.as_deref(),
        "madelung",
        &SINGULARITIES,
    )?;
    let bse = block.bse.as_ref().map(resolve_bse).transpose()?;
    resolved
        .spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell")
        .gw = Some(Box::new(CellGwSpec {
        mesh: Some(mesh),
        bands: block.bands,
        cutoff_ha: block.cutoff_ha,
        kpoints: Some(kpoints),
        solution: Some(solution.into()),
        singularity: Some(singularity.into()),
        bse,
    }));
    Ok(())
}

/// `cell.gw.bse` with its defaults written in.
fn resolve_bse(block: &CellBseSpec) -> Result<CellBseSpec> {
    let nstates = block.nstates.unwrap_or(BSE_STATES);
    if nstates == 0 || nstates > bse::MAX_TRANSITIONS {
        return Err(invalid(
            "cell.gw.bse.nstates",
            &format!("between 1 and {} excitons", bse::MAX_TRANSITIONS),
        ));
    }
    let broadening = block
        .broadening
        .unwrap_or(SpectrumControls::default().broadening);
    if !(broadening.is_finite() && broadening > 0.0) {
        return Err(invalid(
            "cell.gw.bse.broadening",
            "a positive Lorentzian half-width in Hartree",
        ));
    }
    for (field, value) in [
        ("cell.gw.bse.valence", block.valence),
        ("cell.gw.bse.conduction", block.conduction),
    ] {
        if value == Some(0) {
            return Err(invalid(
                field,
                "at least one band; drop the member for every band of the window",
            ));
        }
    }
    let kernel = spelling(
        "cell.gw.bse.kernel",
        block.kernel.as_deref(),
        "singlet",
        &KERNELS,
    )?;
    Ok(CellBseSpec {
        tda: Some(block.tda.unwrap_or(true)),
        nstates: Some(nstates),
        broadening: Some(broadening),
        kernel: Some(kernel.into()),
        valence: block.valence,
        conduction: block.conduction,
    })
}

fn spelling<T: Copy>(
    field: &str,
    given: Option<&str>,
    default: &'static str,
    table: &[(&'static str, T)],
) -> Result<&'static str> {
    let name = given.unwrap_or(default);
    table
        .iter()
        .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
        .map(|(spelling, _)| *spelling)
        .ok_or_else(|| {
            invalid(
                field,
                &format!(
                    "expected one of {}; got {name:?}",
                    table
                        .iter()
                        .map(|(s, _)| format!("{s:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })
}

fn lookup<T: Copy>(table: &[(&str, T)], name: Option<&str>, default: T) -> T {
    name.and_then(|n| table.iter().find(|(s, _)| *s == n).map(|(_, v)| *v))
        .unwrap_or(default)
}

/// The engine's controls of a resolved job.
fn controls(block: &CellGwSpec) -> Controls {
    let mesh = block.mesh.unwrap_or([1; 3]).map(|n| n as usize);
    let mut controls = Controls::new(mesh, block.bands as usize, block.cutoff_ha);
    controls.states = States::Edges(block.kpoints.clone().unwrap_or_else(|| vec![0]));
    controls.solution = lookup(&SOLUTIONS, block.solution.as_deref(), Solution::Linearised);
    controls.singularity = lookup(
        &SINGULARITIES,
        block.singularity.as_deref(),
        Singularity::Madelung,
    );
    controls
}

/// Run the quasiparticles on the converged ground state and record them.
///
/// # Errors
/// Everything `qemicore_wannier::gw::run` refuses, verbatim, and
/// cancellation.
pub(super) fn run(ctx: &Ctx, ground: &Ground, resolved: &Resolved) -> Result<PlaneWaveGw> {
    let block = resolved
        .cell()
        .gw
        .as_deref()
        .ok_or_else(|| qemicore_common::QError::Internal {
            location: "plane_wave::quasiparticle::run".into(),
            message: "a G0W0 job reached its stage without cell.gw".into(),
        })?;
    let controls = controls(block);
    let (computed, bse) = match &block.bse {
        None => (gw::run(ctx, ground, &controls)?, None),
        Some(spec) => {
            // The states gw::run would compute, kept for the BSE.
            let bloch = qemicore_wannier::bloch::run(
                ctx,
                ground,
                &qemicore_wannier::bloch::Controls {
                    mesh: controls.mesh,
                    bands: controls.bands + 1,
                    davidson: controls.davidson,
                },
            )?;
            let computed = gw::run_with(ctx, ground, &bloch, &controls)?;
            let excitons = excitons(ctx, ground, &bloch, &controls, spec, &computed)?;
            (computed, Some(excitons))
        }
    };
    Ok(PlaneWaveGw {
        track: "research".into(),
        mesh: computed.mesh,
        bands: computed.bands,
        cutoff_ha: computed.cutoff,
        solution: block.solution.clone().unwrap_or_default(),
        singularity: block.singularity.clone().unwrap_or_default(),
        occupied: computed.occupied,
        fermi_level: computed.fermi_level,
        kohn_sham_gap: computed.kohn_sham_gap,
        gap: computed.gap,
        epsilon: computed.macroscopic.tensor,
        epsilon_without_local_fields: computed.macroscopic.without_local_fields,
        madelung: computed.madelung,
        plane_waves: computed.plane_waves,
        largest_residual: computed.largest_residual,
        quasiparticles: computed
            .quasiparticles
            .iter()
            .map(|q| PlaneWaveQuasiparticle {
                kpoint: q.kpoint,
                fractional: q.fractional,
                band: q.band,
                mean_field: q.mean_field,
                exchange: q.exchange,
                exchange_truncated: q.exchange_truncated,
                exchange_madelung: q.exchange_madelung,
                potential: q.potential,
                correlation: q.correlation,
                renormalisation: q.renormalisation,
                energy: q.energy,
                continuation_spread: q.continuation_spread,
                budget: q.budget.clone(),
            })
            .collect(),
        warnings: computed.warnings.clone(),
        omitted: computed.omitted.clone(),
        bse,
    })
}

/// The BSE on the G₀W₀ job's own states and levels, recorded.
#[allow(clippy::too_many_lines)] // The controls, the run, then the record field by field.
fn excitons(
    ctx: &Ctx,
    ground: &Ground,
    bloch: &qemicore_wannier::bloch::Bloch,
    gw_controls: &Controls,
    spec: &CellBseSpec,
    quasiparticles: &GwResult,
) -> Result<PlaneWaveBse> {
    let occupied = quasiparticles.occupied;
    let valence = spec.valence.unwrap_or(occupied);
    let conduction = spec
        .conduction
        .unwrap_or_else(|| gw_controls.bands.saturating_sub(occupied));
    let mut controls = bse::Controls::new(
        gw_controls.mesh,
        (valence, conduction),
        gw_controls.bands,
        gw_controls.cutoff,
    );
    controls.kernel = lookup(&KERNELS, spec.kernel.as_deref(), Kernel::Singlet);
    controls.tamm_dancoff = spec.tda.unwrap_or(true);
    controls.states = spec.nstates.unwrap_or(BSE_STATES);
    controls.spectrum = Some(SpectrumControls {
        broadening: spec
            .broadening
            .unwrap_or(SpectrumControls::default().broadening),
        ..SpectrumControls::default()
    });
    let result = bse::run_with(
        ctx,
        ground,
        bloch,
        &controls,
        Levels::Quasiparticles(quasiparticles),
    )?;
    let (levels, shifts) = match result.levels {
        LevelSource::Quasiparticles => ("quasiparticles", None),
        LevelSource::QuasiparticleShift {
            valence,
            conduction,
        } => ("quasiparticle_shift", Some([valence, conduction])),
        LevelSource::KohnSham => ("kohn_sham", None),
        LevelSource::Scissor(shift) => ("scissor", Some([0.0, shift])),
    };
    let absorption = result.spectrum.as_ref().map(|spectrum| {
        let mean: Vec<f64> = spectrum
            .interacting
            .iter()
            .map(|v| (v[0] + v[1] + v[2]) / 3.0)
            .collect();
        let (peak, peak_epsilon2) = mean.iter().zip(&spectrum.frequencies).fold(
            (0.0, f64::NEG_INFINITY),
            |(w, top), (&v, &f)| {
                if v > top { (f, v) } else { (w, top) }
            },
        );
        #[expect(clippy::cast_precision_loss, reason = "a grid of a few hundred points")]
        let points = spectrum.frequencies.len() as f64;
        PlaneWaveAbsorption {
            broadening: spectrum.broadening,
            grid: [
                spectrum.frequencies.first().copied().unwrap_or(0.0),
                spectrum.frequencies.last().copied().unwrap_or(0.0),
                points,
            ],
            onset_fraction: ONSET_FRACTION,
            onset: spectrum.onset(&spectrum.interacting, ONSET_FRACTION),
            independent_onset: spectrum.onset(&spectrum.independent, ONSET_FRACTION),
            peak,
            peak_epsilon2,
            static_epsilon1: spectrum.static_interacting,
            static_independent: spectrum.static_independent,
        }
    });
    Ok(PlaneWaveBse {
        kernel: KERNELS
            .iter()
            .find(|(_, k)| *k == result.kernel)
            .map_or("singlet", |(name, _)| *name)
            .into(),
        tda: result.tamm_dancoff,
        dimension: result.dimension,
        window: [result.window.0, result.window.1],
        levels: levels.into(),
        shifts,
        quasiparticle_gap: result.quasiparticle_gap,
        kohn_sham_gap: result.kohn_sham_gap,
        binding_energy: result.binding_energy,
        screened_madelung: result.screened_madelung,
        kernel_plane_waves: result.kernel_plane_waves,
        hermiticity: result.hermiticity,
        stability: result.stability,
        largest_residual: result.largest_residual,
        excitons: result
            .excitons
            .iter()
            .map(|e| PlaneWaveExciton {
                energy: e.energy,
                kpoint: e.kpoint,
                valence: e.valence,
                conduction: e.conduction,
                weight: e.weight,
                dipole: e.dipole,
                budget: e.budget.clone(),
            })
            .collect(),
        absorption,
        warnings: result.warnings.clone(),
        omitted: result.omitted.clone(),
    })
}
