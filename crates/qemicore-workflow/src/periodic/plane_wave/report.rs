//! From the plane-wave engine's own types to the result block: every number
//! is copied, none is recomputed, and the engine calls for bands and
//! densities of states are made here with the controls the job resolved.

use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::cell::{
        PlaneWaveBands, PlaneWaveBandsSpec, PlaneWaveDos, PlaneWaveDosSpec, PlaneWaveEnergies,
        PlaneWaveExchange, PlaneWaveExchangeCycle, PlaneWaveForces, PlaneWaveGap, PlaneWaveHistory,
        PlaneWaveHubbardOccupation, PlaneWaveKPoint, PlaneWaveMagnetisation, PlaneWavePathLabel,
        PlaneWavePseudopotential, PlaneWaveResult, PlaneWaveStress,
    },
};
use qemicore_pbc::Lattice;
use qemicore_pw::{
    bands, dos, exchange, forces::Forces, noncollinear, occupations::Occupations, scf::Ground,
    stress::Stress,
};

use super::{GPA_PER_HARTREE_PER_BOHR3, Resolved, bravais, invalid};

const SMEARED_GAP: &str =
    "the bands are filled by smearing, which decides no gap; fixed occupations report one";
const NO_EMPTY_BAND: &str = "no empty band was computed in this spin channel; raise cell.plane_wave.extra_bands (or the band count of the path) to see the conduction edge";

/// Bands filled in each spin channel of a ground state with fixed occupations.
fn occupied(ground: &Ground) -> Option<Vec<usize>> {
    if ground.settings().occupations != Occupations::Fixed {
        return None;
    }
    ground.kpoints.first().map(|k| {
        k.occupations
            .iter()
            .map(|channel| channel.iter().filter(|f| **f > 0.5).count())
            .collect()
    })
}

/// Band edges of `levels[k][spin][band]` for the bands `filled` in each
/// spin channel (`None` with smearing), with the reason when there are none
/// to report.
fn gaps(
    filled: Option<Vec<usize>>,
    levels: &[Vec<Vec<f64>>],
) -> (Vec<PlaneWaveGap>, Option<String>) {
    let Some(filled) = filled else {
        return (Vec::new(), Some(SMEARED_GAP.into()));
    };
    let mut out = Vec::new();
    for (spin, &count) in filled.iter().enumerate() {
        let channel: Vec<Vec<f64>> = levels.iter().map(|k| k[spin].clone()).collect();
        if count == 0 || channel.iter().any(|k| k.len() <= count) {
            return (Vec::new(), Some(NO_EMPTY_BAND.into()));
        }
        let Ok(gap) = bands::gap(&channel, count) else {
            return (Vec::new(), Some(NO_EMPTY_BAND.into()));
        };
        out.push(PlaneWaveGap {
            spin,
            occupied: count,
            valence_maximum_ha: gap.valence_maximum.0,
            valence_kpoint: gap.valence_maximum.1,
            conduction_minimum_ha: gap.conduction_minimum.0,
            conduction_kpoint: gap.conduction_minimum.1,
            indirect_ha: gap.indirect,
            direct_ha: gap.direct.0,
            direct_kpoint: gap.direct.1,
            metallic: gap.is_metal(),
            indirect: gap.is_indirect(),
        });
    }
    (out, None)
}

/// The block of a ground state, before any property is attached.
#[allow(clippy::too_many_lines)] // One line per member of the block.
pub(super) fn block(ground: &Ground, resolved: &Resolved) -> PlaneWaveResult {
    let system = ground.system();
    let settings = ground.settings();
    let e = &ground.energies;
    let smeared = settings.occupations != Occupations::Fixed;
    let record = resolved.block().eigenvalues.unwrap_or(true);
    let levels: Vec<Vec<Vec<f64>>> = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues.clone())
        .collect();
    let (gaps, gap_note) = gaps(occupied(ground), &levels);
    let last = ground.history.last();
    let before = ground.history.iter().rev().nth(1);
    PlaneWaveResult {
        functional: resolved.functional.name().to_string(),
        pseudopotentials: system
            .species()
            .iter()
            .map(|s| PlaneWavePseudopotential {
                symbol: s.symbol.clone(),
                z_valence: s.z_valence,
                functional: s.functional.clone(),
                cutoff_hints_ha: s.cutoff_hints,
            })
            .collect(),
        cutoff_ha: settings.cutoff.as_hartree(),
        divisions: settings.kmesh.divisions,
        grid: system.grid().dims(),
        plane_waves: (0..ground.kpoints.len())
            .map(|k| ground.block(k).sphere().len())
            .max()
            .unwrap_or(0),
        bands: levels
            .first()
            .and_then(|k| k.first())
            .map_or(0, Vec::len),
        electrons: ground.electrons,
        spin_channels: levels.first().map_or(0, Vec::len),
        symmetry_operations: ground.reduction().map(|r| r.operations().len()),
        converged: ground.converged,
        energies: PlaneWaveEnergies {
            kinetic: e.kinetic,
            local: e.local,
            alpha_z: e.alpha_z,
            nonlocal: e.nonlocal,
            hartree: e.hartree,
            xc: e.xc,
            ewald: e.ewald,
            entropy: e.entropy,
            hubbard: e.hubbard,
            dipole: e.dipole,
            total: e.total,
            free: e.free,
            zero_width: e.zero_width,
            harris_foulkes: e.harris_foulkes,
            exact_exchange: e.exact_exchange,
            solvation: e.solvation,
        },
        reported: if smeared { "free" } else { "total" }.into(),
        reported_because: if smeared {
            "with smearing the engine's forces and stress are derivatives of the free energy F = E − σS and its convergence ladder compares F, so F is the energy the gradient and the error terms are about; the internal energy and the σ → 0 estimate are beside it"
        } else {
            "with fixed occupations the internal energy, the free energy and the σ → 0 estimate are one number"
        }
        .into(),
        fermi_levels_ha: ground.fermi_levels.clone(),
        magnetisation: ground
            .magnetisation
            .map(|(total, absolute)| PlaneWaveMagnetisation { total, absolute }),
        kpoints: ground
            .kpoints
            .iter()
            .map(|k| PlaneWaveKPoint {
                fractional: k.fractional,
                weight: k.weight,
                eigenvalues_ha: record.then(|| k.eigenvalues.clone()),
                occupations: record.then(|| k.occupations.clone()),
            })
            .collect(),
        gaps,
        gap_note,
        history: PlaneWaveHistory {
            cycles: ground.history.len(),
            first_energy_ha: ground.history.first().map_or(f64::NAN, |c| c.energy),
            last_energy_change_ha: match (last, before) {
                (Some(last), Some(before)) => last.energy - before.energy,
                _ => 0.0,
            },
            last_density_residual: last.map_or(f64::NAN, |c| c.density_residual),
            harris_foulkes_gap_ha: last.map_or(f64::NAN, |c| c.energy - c.harris_foulkes),
            applications: ground.history.iter().map(|c| c.applications).sum(),
        },
        slab_dipole: ground.dipole,
        hubbard: ground
            .hubbard
            .iter()
            .map(|o| PlaneWaveHubbardOccupation {
                site: o.shell.site,
                l: o.shell.l,
                u_ha: o.shell.u,
                traces: o.traces.clone(),
                energy_ha: o.energy,
            })
            .collect(),
        warnings: ground.warnings.clone(),
        forces: None,
        stress: None,
        stress_refusal: None,
        band_structure: None,
        dos: None,
        ladder: None,
        downfold: None,
        relaxation: None,
        phonons: None,
        dielectric: None,
        budget: None,
        exchange: ground
            .exchange
            .as_ref()
            .map(|report| exchange_block(report, settings.exchange.tolerance)),
        dfpt: None,
        dfpt_phonons: None,
        noncollinear: None,
        gw: None,
        qdet: None,
        solvation: None,
        fixed_potential: None,
    }
}

/// The block of a non-collinear ground state, before its spin record is
/// attached: the members the collinear block carries, read from the spinor
/// run (one channel of spinor states, each holding one electron).
#[allow(clippy::too_many_lines)] // One line per member of the block.
pub(super) fn spinor_block(ground: &noncollinear::Ground, resolved: &Resolved) -> PlaneWaveResult {
    let system = ground.system();
    let settings = ground.settings();
    let e = &ground.energies;
    let smeared = settings.occupations != Occupations::Fixed;
    let record = resolved.block().eigenvalues.unwrap_or(true);
    let levels: Vec<Vec<Vec<f64>>> = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues.clone())
        .collect();
    // Fixed occupations fill one spinor state per electron.
    let filled = (!smeared).then(|| {
        ground
            .kpoints
            .first()
            .map(|k| {
                k.occupations
                    .iter()
                    .map(|channel| channel.iter().filter(|f| **f > 0.5).count())
                    .collect()
            })
            .unwrap_or_default()
    });
    let (gaps, gap_note) = gaps(filled, &levels);
    let last = ground.history.last();
    let before = ground.history.iter().rev().nth(1);
    PlaneWaveResult {
        functional: resolved.functional.name().to_string(),
        pseudopotentials: system
            .species()
            .iter()
            .map(|s| PlaneWavePseudopotential {
                symbol: s.symbol.clone(),
                z_valence: s.z_valence,
                functional: s.functional.clone(),
                cutoff_hints_ha: s.cutoff_hints,
            })
            .collect(),
        cutoff_ha: settings.cutoff.as_hartree(),
        divisions: settings.kmesh.divisions,
        grid: system.grid().dims(),
        plane_waves: (0..ground.kpoints.len())
            .map(|k| ground.block(k).sphere().len())
            .max()
            .unwrap_or(0),
        bands: levels
            .first()
            .and_then(|k| k.first())
            .map_or(0, Vec::len),
        electrons: ground.electrons,
        spin_channels: levels.first().map_or(0, Vec::len),
        symmetry_operations: None,
        converged: ground.converged,
        energies: PlaneWaveEnergies {
            kinetic: e.kinetic,
            local: e.local,
            alpha_z: e.alpha_z,
            nonlocal: e.nonlocal,
            hartree: e.hartree,
            xc: e.xc,
            ewald: e.ewald,
            entropy: e.entropy,
            hubbard: e.hubbard,
            dipole: e.dipole,
            total: e.total,
            free: e.free,
            zero_width: e.zero_width,
            harris_foulkes: e.harris_foulkes,
            exact_exchange: e.exact_exchange,
            solvation: e.solvation,
        },
        reported: if smeared { "free" } else { "total" }.into(),
        reported_because: if smeared {
            "with smearing the free energy F = E − σS is the variational energy of the cycle; the internal energy and the σ → 0 estimate are beside it"
        } else {
            "with fixed occupations the internal energy, the free energy and the σ → 0 estimate are one number"
        }
        .into(),
        fermi_levels_ha: vec![ground.fermi_level],
        magnetisation: None,
        kpoints: ground
            .kpoints
            .iter()
            .map(|k| PlaneWaveKPoint {
                fractional: k.fractional,
                weight: k.weight,
                eigenvalues_ha: record.then(|| k.eigenvalues.clone()),
                occupations: record.then(|| k.occupations.clone()),
            })
            .collect(),
        gaps,
        gap_note,
        history: PlaneWaveHistory {
            cycles: ground.history.len(),
            first_energy_ha: ground.history.first().map_or(f64::NAN, |c| c.energy),
            last_energy_change_ha: match (last, before) {
                (Some(last), Some(before)) => last.energy - before.energy,
                _ => 0.0,
            },
            last_density_residual: last.map_or(f64::NAN, |c| c.density_residual),
            harris_foulkes_gap_ha: last.map_or(f64::NAN, |c| c.energy - c.harris_foulkes),
            applications: ground.history.iter().map(|c| c.applications).sum(),
        },
        slab_dipole: None,
        hubbard: Vec::new(),
        warnings: ground.warnings.clone(),
        forces: None,
        stress: None,
        stress_refusal: None,
        band_structure: None,
        dos: None,
        ladder: None,
        downfold: None,
        relaxation: None,
        phonons: None,
        dielectric: None,
        budget: None,
        exchange: None,
        dfpt: None,
        dfpt_phonons: None,
        noncollinear: None,
        gw: None,
        qdet: None,
        solvation: None,
        fixed_potential: None,
    }
}

/// The outer cycle of a hybrid, as the engine recorded it.
fn exchange_block(report: &exchange::Report, tolerance: f64) -> PlaneWaveExchange {
    PlaneWaveExchange {
        fraction: report.fraction,
        kernel: match report.kernel {
            exchange::Kernel::Truncated { .. } => "truncated",
            exchange::Kernel::Screened { .. } => "screened",
        }
        .into(),
        application: super::resolve::application_name(report.application).into(),
        tolerance,
        cycles: report
            .cycles
            .iter()
            .map(|c| PlaneWaveExchangeCycle {
                exchange_energy: c.exchange_energy,
                energy: c.energy,
                error: c.error.is_finite().then_some(c.error),
                inner_cycles: c.inner_cycles,
            })
            .collect(),
    }
}

/// The engine's forces, as it decomposes them; the continuum's part only
/// for a solvated job, so that every other forces block is the document it
/// was.
pub(super) fn forces(forces: &Forces, solvated: bool) -> PlaneWaveForces {
    PlaneWaveForces {
        total: forces.total.clone(),
        local: forces.local.clone(),
        nonlocal: forces.nonlocal.clone(),
        core: forces.core.clone(),
        ewald: forces.ewald.clone(),
        hubbard: forces.hubbard.clone(),
        dipole: forces.dipole.clone(),
        solvation: solvated.then(|| forces.solvation.clone()),
        net: forces.net,
    }
}

/// The engine's stress, with the same tensor and pressure in GPa; the
/// exact-exchange part only for a hybrid, so that every other stress block
/// is the document it was; the continuum's part only for a solvated job.
pub(super) fn stress(stress: &Stress, hybrid: bool, solvated: bool) -> PlaneWaveStress {
    PlaneWaveStress {
        total_ha_per_bohr3: stress.total,
        total_gpa: stress
            .total
            .map(|row| row.map(|x| x * GPA_PER_HARTREE_PER_BOHR3)),
        kinetic: stress.kinetic,
        hartree: stress.hartree,
        xc: stress.xc,
        local: stress.local,
        nonlocal: stress.nonlocal,
        ewald: stress.ewald,
        exact_exchange: hybrid.then_some(stress.exact_exchange),
        solvation: solvated.then_some(stress.solvation),
        pressure_ha_per_bohr3: stress.pressure,
        pressure_gpa: stress.pressure * GPA_PER_HARTREE_PER_BOHR3,
    }
}

/// The k points of a resolved path, with the labels of a standard one.
///
/// # Errors
/// The engine's refusal of a standard path for a lattice that is not in the
/// primitive setting it is tabulated for.
pub(super) fn path(
    lattice: &Lattice,
    spec: &PlaneWaveBandsSpec,
) -> Result<(Vec<[f64; 3]>, Vec<PlaneWavePathLabel>)> {
    let Some(name) = &spec.standard_path else {
        return Ok((spec.kpoints.clone().unwrap_or_default(), Vec::new()));
    };
    let setting = bravais(name);
    let subdivisions = spec.subdivisions.unwrap_or(super::DEFAULT_SUBDIVISIONS) as usize;
    let points = bands::path(lattice, setting, subdivisions)?;
    let mut labels = Vec::new();
    let mut start = 0;
    for segment in bands::standard_path(setting) {
        for (position, label) in segment.iter().enumerate() {
            labels.push(PlaneWavePathLabel {
                index: start + position * subdivisions,
                label: (*label).to_string(),
            });
        }
        start += (segment.len() - 1) * subdivisions + 1;
    }
    if points.len() > super::MAX_PATH_POINTS {
        return Err(invalid(
            "cell.bands.subdivisions",
            &format!(
                "the path has {} k points; at most {} are computed",
                points.len(),
                super::MAX_PATH_POINTS
            ),
        ));
    }
    Ok((points, labels))
}

/// Bands at fixed density along the resolved path.
///
/// # Errors
/// Everything `qemicore_pw::bands::run` refuses.
pub(super) fn band_structure(
    ctx: &Ctx,
    ground: &Ground,
    spec: &PlaneWaveBandsSpec,
) -> Result<PlaneWaveBands> {
    let (points, labels) = path(&ground.system().cell().lattice(), spec)?;
    let count = spec.bands.map_or(0, |n| n as usize);
    let computed = bands::run(ctx, ground, &points, count)?;
    let (gaps, gap_note) = gaps(occupied(ground), &computed.eigenvalues);
    Ok(PlaneWaveBands {
        standard_path: spec.standard_path.clone(),
        labels,
        kpoints: computed.kpoints,
        distance_per_bohr: computed.distance,
        eigenvalues_ha: computed.eigenvalues,
        largest_residual_ha: computed.largest_residual,
        gaps,
        gap_note,
    })
}

/// The spinor band structure of a non-collinear ground state along the
/// requested path: one channel, one electron per state, the gaps over the
/// states the mesh fills.
///
/// # Errors
/// Everything `bands::run_noncollinear` refuses, and an invalid path.
pub(super) fn spinor_band_structure(
    ctx: &Ctx,
    ground: &noncollinear::Ground,
    spec: &PlaneWaveBandsSpec,
) -> Result<PlaneWaveBands> {
    let (points, labels) = path(&ground.system().cell().lattice(), spec)?;
    let count = spec.bands.map_or(0, |n| n as usize);
    let computed = bands::run_noncollinear(ctx, ground, &points, count)?;
    let filled = (ground.settings().occupations == Occupations::Fixed).then(|| {
        ground
            .kpoints
            .first()
            .map(|k| {
                k.occupations
                    .iter()
                    .map(|channel| channel.iter().filter(|f| **f > 0.5).count())
                    .collect()
            })
            .unwrap_or_default()
    });
    let (gaps, gap_note) = gaps(filled, &computed.eigenvalues);
    Ok(PlaneWaveBands {
        standard_path: spec.standard_path.clone(),
        labels,
        kpoints: computed.kpoints,
        distance_per_bohr: computed.distance,
        eigenvalues_ha: computed.eigenvalues,
        largest_residual_ha: computed.largest_residual,
        gaps,
        gap_note,
    })
}

/// The density of states of the self-consistent mesh.
///
/// # Errors
/// Everything `qemicore_pw::dos::run` refuses.
pub(super) fn density_of_states(
    ctx: &Ctx,
    ground: &Ground,
    spec: &PlaneWaveDosSpec,
) -> Result<PlaneWaveDos> {
    let levels: Vec<Vec<Vec<f64>>> = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues.clone())
        .collect();
    let weights: Vec<f64> = ground.kpoints.iter().map(|k| k.weight).collect();
    let window = spec.window_ha.unwrap_or_else(|| {
        let margin = spec.margin_widths.unwrap_or(super::DEFAULT_DOS_MARGIN) * spec.width_ha;
        let all = || levels.iter().flatten().flatten().copied();
        [
            all().fold(f64::INFINITY, f64::min) - margin,
            all().fold(f64::NEG_INFINITY, f64::max) + margin,
        ]
    });
    let points = spec.points.unwrap_or(super::DEFAULT_DOS_POINTS) as usize;
    let computed = dos::run(
        ctx,
        &levels,
        &weights,
        spec.width_ha,
        (window[0], window[1]),
        points,
    )?;
    let channels = computed.density.len();
    let bands = levels.first().and_then(|k| k.first()).map_or(0, Vec::len);
    #[allow(clippy::cast_precision_loss)] // A band count, at most the eigensolver's ceiling.
    let states = bands as f64 * if channels == 1 { 2.0 } else { 1.0 };
    Ok(PlaneWaveDos {
        width_ha: spec.width_ha,
        window_ha: window,
        integrated_at_top: computed
            .integrated
            .iter()
            .map(|channel| channel.last().copied().unwrap_or(0.0))
            .collect(),
        energies_ha: computed.energies,
        density_per_ha: computed.density,
        integrated: computed.integrated,
        states,
        electrons: ground.electrons,
    })
}
