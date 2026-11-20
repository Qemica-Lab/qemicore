//! `cell.phonons.qha`: the quasi-harmonic approximation over a scan of
//! volumes (`qemicore_opt::phonons::qha`).
//!
//! # What runs at each volume
//!
//! The input lattice is scaled isotropically to each volume of the scan,
//! the fractional positions kept. With `relax` (the default) the internal
//! coordinates are then relaxed at that volume, the cell held, by the same
//! driver and closure as `task.prop = "optimize"` with
//! `cell.relax.strain_mask` all six (`qemicore_opt::cell` on the forces);
//! the space group is held when the job's mesh is reduced by it. The static
//! energy `E(V)` is the free energy of the structure reached, and the
//! phonons at that structure are computed by the job's own method — the
//! same supercell, mesh, temperatures, displacement and, with
//! `cell.phonons.symmetry = "detect"`, the operations detected afresh at
//! that structure.
//!
//! # What is reported
//!
//! Every volume with its energy, its relaxation and its harmonic
//! thermodynamics, and the quasi-harmonic state at each temperature of the
//! job. A volume with imaginary modes on the mesh, or a Gibbs energy whose
//! minimum lies outside the scanned volumes at some temperature, is not an
//! error of the job: the volumes are kept, no state is reported, and
//! `refused` says why — the method refuses to extrapolate, and so does the
//! record.
//!
//! # What is refused
//!
//! A slab (its volume is not that of a crystal under hydrostatic pressure),
//! and beside `qha` the members that would multiply its cost or are wrong
//! away from equilibrium: `invariance` (every volume but one is under
//! stress), `convergence`, `tdep` and `conductivity`.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        cell::{CellPhononSpec, CellRelaxSpec, PlaneWaveSymmetry},
        phonon_fit::{CellPhononQhaSpec, PhononQhaResult, PhononQhaState, PhononQhaVolume},
    },
    units::Length,
};
use qemicore_opt::cell::{GPA_PER_ATOMIC_PRESSURE, MAX_FORCE};
use qemicore_opt::phonons::{self, qha};
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_pw::scf;

use super::super::{Resolved, invalid, not_converged, resolve, unsupported};
use super::extended::{self, Engine};

/// Largest number of volumes in a scan.
pub(crate) const MAX_VOLUMES: u32 = 32;
/// Smallest and largest fraction of the input volume a scan may reach.
pub(crate) const VOLUME_FRACTIONS: [f64; 2] = [0.5, 1.5];
/// Warning code of a scan that reported no state.
pub(crate) const QHA_WARNING: &str = "PHONON_QHA_REFUSED";

/// Validate `cell.phonons.qha` and write its canonical spelling.
///
/// # Errors
/// `INVALID_INPUT` naming the member, `UNSUPPORTED` for a slab.
#[allow(clippy::too_many_lines)] // One paragraph per member.
pub(crate) fn resolve_block(
    block: &CellPhononSpec,
    sheet: bool,
) -> Result<Option<CellPhononQhaSpec>> {
    let Some(asked) = &block.qha else {
        return Ok(None);
    };
    let field = |member: &str| format!("cell.phonons.qha.{member}");
    if sheet {
        return Err(unsupported(
            "cell.phonons.qha on a slab",
            "the quasi-harmonic approximation minimises the Gibbs energy over the volume of a bulk crystal under hydrostatic pressure; a slab's volume includes its vacuum",
        ));
    }
    for (member, present) in [
        ("invariance", block.invariance.is_some()),
        ("convergence", block.convergence.is_some()),
        ("tdep", block.tdep.is_some()),
        ("conductivity", block.conductivity.is_some()),
    ] {
        if present {
            return Err(invalid(
                &format!("cell.phonons.{member}"),
                "not offered beside cell.phonons.qha: run it as its own phonon job at the volume of interest (the invariance conditions assert zero stress, which every volume of a scan but one violates)",
            ));
        }
    }
    let (volumes, range, count) = match (
        &asked.volumes_bohr3,
        asked.volume_range,
        asked.volume_count,
    ) {
        (Some(volumes), None, None) => {
            let count = u32::try_from(volumes.len()).unwrap_or(u32::MAX);
            if count < qha_min() || count > MAX_VOLUMES {
                return Err(invalid(
                    &field("volumes_bohr3"),
                    &format!(
                        "between {} and {MAX_VOLUMES} volumes of the primitive cell",
                        qha_min()
                    ),
                ));
            }
            let mut sorted = volumes.clone();
            sorted.sort_by(f64::total_cmp);
            if sorted.iter().any(|v| !(v.is_finite() && *v > 0.0))
                || sorted.windows(2).any(|w| w[0].to_bits() == w[1].to_bits())
            {
                return Err(invalid(
                    &field("volumes_bohr3"),
                    "finite, positive and distinct volumes in Bohr³",
                ));
            }
            (Some(sorted), None, None)
        }
        (None, Some(range), Some(count)) => {
            if !(range[0].is_finite()
                && range[1].is_finite()
                && range[0] >= VOLUME_FRACTIONS[0]
                && range[1] <= VOLUME_FRACTIONS[1]
                && range[0] < range[1])
            {
                return Err(invalid(
                    &field("volume_range"),
                    &format!(
                        "the smallest and the largest volume as fractions of the input cell's, increasing, within {} to {}",
                        VOLUME_FRACTIONS[0], VOLUME_FRACTIONS[1]
                    ),
                ));
            }
            if count < qha_min() || count > MAX_VOLUMES {
                return Err(invalid(
                    &field("volume_count"),
                    &format!("between {} and {MAX_VOLUMES} volumes", qha_min()),
                ));
            }
            (None, Some(range), Some(count))
        }
        _ => {
            return Err(invalid(
                &field("volumes_bohr3"),
                "give the volumes either as volumes_bohr3 (Bohr³ of the primitive cell) or as volume_range with volume_count, one of the two",
            ));
        }
    };
    let pressure = asked.pressure_gpa.unwrap_or(0.0);
    if !pressure.is_finite() {
        return Err(invalid(&field("pressure_gpa"), "a finite pressure in GPa"));
    }
    let relax = asked.relax.unwrap_or(true);
    let max_force = match (relax, asked.max_force_ha_per_bohr) {
        (false, Some(_)) => {
            return Err(invalid(
                &field("max_force_ha_per_bohr"),
                "the threshold of the relaxation at each volume; with relax = false there is none, and a threshold accepted and discarded is not offered",
            ));
        }
        (false, None) => None,
        (true, force) => {
            let force = force.unwrap_or(MAX_FORCE);
            if !(force.is_finite() && force > 0.0) {
                return Err(invalid(
                    &field("max_force_ha_per_bohr"),
                    "a finite, positive force in Hartree per Bohr",
                ));
            }
            Some(force)
        }
    };
    Ok(Some(CellPhononQhaSpec {
        volumes_bohr3: volumes,
        volume_range: range,
        volume_count: count,
        pressure_gpa: Some(pressure),
        relax: Some(relax),
        max_force_ha_per_bohr: max_force,
    }))
}

fn qha_min() -> u32 {
    u32::try_from(qemicore_resource::materials::eos::MIN_POINTS).unwrap_or(4)
}

/// The volumes of a canonical scan, ascending, for a cell of volume `v0`.
pub(crate) fn volumes(asked: &CellPhononQhaSpec, v0: f64) -> Vec<f64> {
    match (&asked.volumes_bohr3, asked.volume_range, asked.volume_count) {
        (Some(volumes), _, _) => volumes.clone(),
        (None, Some([low, high]), Some(count)) => {
            let n = count.max(2);
            (0..n)
                .map(|i| v0 * (low + (high - low) * f64::from(i) / f64::from(n - 1)))
                .collect()
        }
        _ => Vec::new(),
    }
}

/// `crystal` with its lattice scaled to the primitive volume `volume`.
///
/// # Errors
/// The crystal's refusals.
pub(crate) fn scaled(ctx: &Ctx, crystal: &Crystal, volume: f64) -> Result<(Crystal, f64)> {
    let scale = (volume / crystal.lattice().volume_bohr3()).cbrt();
    let rows = crystal
        .lattice()
        .vectors_bohr()
        .map(|v| v.map(|x| Length::bohr(x * scale)));
    let built = Crystal::new(
        ctx,
        Lattice::new(rows)?,
        crystal.periodic(),
        crystal
            .sites()
            .iter()
            .map(|s| Site {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
    )?;
    Ok((built, scale))
}

/// The document of the relaxation at one volume: the primitive job's
/// controls, the atoms alone in a held cell, the space group held when the
/// mesh is reduced by it.
fn relaxation_document(resolved: &Resolved, max_force: f64) -> Result<Resolved> {
    let mut spec = resolved.spec.clone();
    spec.task.prop = "optimize".into();
    let cell = spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell");
    cell.phonons = None;
    let reduced =
        cell.plane_wave.as_ref().and_then(|p| p.symmetry) == Some(PlaneWaveSymmetry::SpaceGroup);
    cell.relax = Some(CellRelaxSpec {
        pressure_gpa: None,
        max_force_ha_per_bohr: Some(max_force),
        max_stress_gpa: None,
        max_cycles: None,
        max_macro_cycles: None,
        reference_tolerance: None,
        fixed_volume: None,
        fixed_shape: None,
        strain_mask: Some([true; 6]),
        fixed_ratios: None,
        fixed_angles: None,
        fixed_atoms: None,
        symmetry: reduced.then(|| "detect".to_owned()),
    });
    resolve::resolve(&spec)
}

/// The scan: at each volume the relaxation, the static energy and the
/// phonons by the job's method, then the quasi-harmonic states.
///
/// # Errors
/// Everything the relaxation, the phonon method and the engine refuse, a
/// relaxation that stops at a limit, and cancellation. A volume with
/// imaginary modes or a minimum outside the scan is reported as `refused`.
#[allow(clippy::too_many_lines, clippy::single_match_else)] // One volume after another, then the fit.
pub(crate) fn run(
    ctx: &Ctx,
    crystal: &Crystal,
    resolved: &Resolved,
    block: &CellPhononSpec,
    supercell: &Resolved,
) -> Result<PhononQhaResult> {
    let asked = block.qha.as_ref().ok_or_else(|| QError::Internal {
        location: "plane_wave::phonons::qha".into(),
        message: "a scan was run without its block".into(),
    })?;
    let stage = ctx.stage("phonon_qha");
    let ctx = &*stage;
    let (masses, _) = super::masses(crystal, block)?;
    let settings = super::settings(block);
    let amplitude = extended::amplitude(block);
    let relax = asked.relax.unwrap_or(true);
    let document = asked
        .max_force_ha_per_bohr
        .filter(|_| relax)
        .map(|force| relaxation_document(resolved, force))
        .transpose()?;
    let v0 = crystal.lattice().volume_bohr3();
    let mut records = Vec::new();
    let mut computed = Vec::new();
    for volume in volumes(asked, v0) {
        ctx.check_cancelled()?;
        let (start, scale) = scaled(ctx, crystal, volume)?;
        let (structure, energy, max_force, relaxation_evaluations) = match &document {
            Some(document) => {
                let outcome = super::super::relax::relax(ctx, &start, document)?;
                if let Some(failure) = outcome.failure {
                    return Err(failure);
                }
                let record = &outcome.record;
                let relaxed = Crystal::new(
                    ctx,
                    Lattice::new(record.lattice_bohr.map(|v| v.map(Length::bohr)))?,
                    start.periodic(),
                    start
                        .sites()
                        .iter()
                        .zip(&record.fractional)
                        .map(|(s, &fractional)| Site { z: s.z, fractional })
                        .collect(),
                )?;
                (
                    relaxed,
                    outcome.ground.energies.free,
                    record.max_force_ha_per_bohr,
                    record.evaluations,
                )
            }
            None => {
                let ground = scf::run(
                    ctx,
                    &start,
                    resolved.functional.as_ref(),
                    &resolved.settings,
                )?;
                if !ground.converged {
                    return Err(not_converged(&ground, "plane_wave/phonons/qha/scf"));
                }
                let forces = qemicore_pw::forces::run(ctx, &ground)?;
                let largest = forces
                    .total
                    .iter()
                    .flatten()
                    .fold(0.0_f64, |m, f| m.max(f.abs()));
                (start, ground.energies.free, largest, 1)
            }
        };
        let operations = if block.symmetry.as_deref() == Some("detect") {
            super::super::relax::detected(ctx, &structure)?.0
        } else {
            Vec::new()
        };
        let engine = Engine::new(
            &structure,
            supercell.functional.as_ref(),
            &supercell.settings,
        );
        let harmonic = extended::harmonic(
            ctx,
            &super::primitive(&structure),
            &masses,
            block,
            &settings,
            &operations,
            amplitude,
            &engine,
        )?;
        let evaluations = harmonic
            .fit
            .as_ref()
            .map_or(harmonic.force_constants.evaluations, |f| {
                f.report.configurations
            });
        let phonons = phonons::evaluate(ctx, harmonic.force_constants, harmonic.plan, &settings)?;
        records.push(PhononQhaVolume {
            volume_bohr3: volume,
            scale,
            energy_ha: energy,
            relaxed: relax,
            max_force_ha_per_bohr: max_force,
            relaxation_evaluations,
            evaluations,
            gamma: super::modes(&phonons.gamma),
            thermodynamics: super::thermo_record(&phonons.thermodynamics),
        });
        computed.push((volume, energy, phonons.thermodynamics));
    }
    let pressure_gpa = asked.pressure_gpa.unwrap_or(0.0);
    let points: Vec<qha::Volume<'_>> = computed
        .iter()
        .map(|(volume, energy, thermodynamics)| qha::Volume {
            volume: *volume,
            energy: *energy,
            thermodynamics,
        })
        .collect();
    let fitted = qha::run(
        ctx,
        &points,
        &qha::Settings {
            pressure: pressure_gpa / GPA_PER_ATOMIC_PRESSURE,
        },
    );
    let (states, refused) = match fitted {
        Ok(fitted) => (
            fitted
                .states
                .iter()
                .map(|s| PhononQhaState {
                    temperature_k: s.temperature,
                    volume_bohr3: s.volume,
                    gibbs_energy_ha: s.gibbs_energy,
                    bulk_modulus_gpa: s.bulk_modulus * GPA_PER_ATOMIC_PRESSURE,
                    bulk_derivative: s.bulk_derivative,
                    thermal_expansion_per_k: s.thermal_expansion,
                    entropy_ha_per_k: s.entropy,
                    heat_capacity_volume_ha_per_k: s.heat_capacity_volume,
                    heat_capacity_pressure_ha_per_k: s.heat_capacity_pressure,
                    gruneisen: s.gruneisen,
                    fit_residual_ha: s.fit_residual,
                })
                .collect(),
            None,
        ),
        Err(QError::InvalidInput { message, .. } | QError::Numeric { message, .. }) => {
            (Vec::new(), Some(message))
        }
        Err(other) => return Err(other),
    };
    Ok(PhononQhaResult {
        pressure_gpa,
        volumes: records,
        states,
        refused,
        omitted: qha::OMITTED.iter().map(|o| (*o).to_owned()).collect(),
    })
}
