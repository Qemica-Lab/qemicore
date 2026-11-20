//! A computed species with an explicit shell of water: the cluster–continuum
//! scheme of [`qemicore_opt::cluster_continuum`], driven through ordinary
//! jobs.
//!
//! # The protocol
//!
//! For the entry's solute `A`, one water `W`, and for every `n = 1 … N` the
//! placed clusters `A·Wₙ` and (for `n ≥ 2`) the water clusters `Wₙ`, each
//! species runs three ordinary jobs in the answer's continuum
//! (`answer.solvation_model`): an optimisation, frequencies at the optimised
//! structure (the semi-numerical Hessian of the continuum gradient, with the
//! entry's temperature and pressure), and a continuum single point there,
//! which converges the field in the continuum and in the gas phase. Charged
//! clusters need the continuum to hold together, so every species — `A` and
//! `W` included — is optimised in it: a solution-phase geometry protocol.
//! Each species' record is then its gas-phase free energy at that geometry
//! (the single point's gas-phase energy with the continuum Hessian's thermal
//! terms) and its fixed-concentration solvation free energy (the single
//! point's solvated less gas-phase energy). The records go to
//! [`qemicore_opt::cluster_continuum::cycle::run`], and the species enters
//! the relation with `A`'s record and the cycles' estimate as its solvation
//! free energy, with the estimate's error sources (the model-form term
//! between the cycles and the convergence term in `n`) as its terms.
//!
//! # Placement
//!
//! The starting clusters come from
//! [`qemicore_opt::cluster_continuum::placement::run`] in the SCF
//! electrostatic potential of the optimised solute: the field of its
//! continuum single point reconverged at the same level, nuclei less
//! `qemicore_ints::esp::electron_potential` of its density
//! (`crate::environment::scf_potential`), the potential the placement is
//! written for. The optimisation then relaxes the placed waters. Water
//! clusters are placed the same way around the optimised water.
//!
//! # Reuse
//!
//! `W` and every `Wₙ` are computed once per job and level: a second species
//! at the same level (the acid and its base) reuses them, keyed by the
//! optimisation job's content hash.
//!
//! # What is skipped
//!
//! A candidate whose optimisation does not converge or whose frequencies show
//! an imaginary mode is dropped with a warning; a shell size left with no
//! candidate is refused, naming it.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{
    AnswerComputedSpeciesSpec, AnswerSolvationModelSpec, AnswerSolvationSpec, AnswerSpeciesSpec,
    AnswerTermSpec, ExplicitShellSpec, JobSpec, MoleculeSpec, ThermoSpec,
};
use qemicore_common::schema::result::{
    AnswerComputedRecord, CalcResult, ClusterContinuumInfo, ClusterRunInfo, ClusterStepInfo, Status,
};
use qemicore_common::{QError, Result};
use qemicore_mol::{Molecule, Point};
use qemicore_opt::cluster_continuum::{cycle, placement};

use super::invalid;

/// The most explicit waters a job may ask for.
pub const MAX_WATERS: u32 = 3;

/// The default largest shell.
pub const DEFAULT_WATERS: u32 = 2;

/// The default number of placed candidates optimised per shell size.
pub const DEFAULT_CANDIDATES: u32 = 1;

/// The resolved controls of an explicit shell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Resolved {
    /// The placement's settings.
    pub(crate) placement: placement::Settings,
    /// The cycles' settings.
    pub(crate) cycle: cycle::Settings,
}

fn spelled<T: Copy>(field: &str, given: &str, table: &[(&str, T)]) -> Result<T> {
    let wanted = given.trim().to_ascii_lowercase().replace('-', "_");
    table
        .iter()
        .find(|(name, _)| *name == wanted)
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            invalid(
                field,
                format!(
                    "unknown value {given:?}; expected {}",
                    table
                        .iter()
                        .map(|(name, _)| format!("{name:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })
}

const CYCLES: [(&str, cycle::Reported); 3] = [
    ("midpoint", cycle::Reported::Midpoint),
    ("monomer", cycle::Reported::Monomer),
    ("cluster", cycle::Reported::Cluster),
];
const EXTRAPOLATIONS: [(&str, cycle::Extrapolation); 2] = [
    ("last_increment", cycle::Extrapolation::LastIncrement),
    ("geometric", cycle::Extrapolation::Geometric),
];
const ENSEMBLES: [(&str, cycle::Ensemble); 2] = [
    ("lowest", cycle::Ensemble::Lowest),
    ("boltzmann", cycle::Ensemble::Boltzmann),
];

fn name_of<T: Copy + PartialEq>(table: &[(&'static str, T)], value: T) -> &'static str {
    table
        .iter()
        .find(|(_, v)| *v == value)
        .map_or("", |(name, _)| name)
}

/// The controls an `explicit_shell` block asks for, validated.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member.
pub(crate) fn resolve(field: &str, shell: &ExplicitShellSpec) -> Result<Resolved> {
    let waters = shell.max_waters.unwrap_or(DEFAULT_WATERS);
    if !(1..=MAX_WATERS).contains(&waters) {
        return Err(invalid(
            &format!("{field}.max_waters"),
            format!("between 1 and {MAX_WATERS} explicit waters; got {waters}"),
        ));
    }
    let candidates = shell.candidates.unwrap_or(DEFAULT_CANDIDATES);
    if candidates == 0 || candidates > 4 {
        return Err(invalid(
            &format!("{field}.candidates"),
            format!("between 1 and 4 candidates per shell size; got {candidates}"),
        ));
    }
    let mut cycle = cycle::Settings::default();
    if let Some(given) = shell.cycle.as_deref() {
        cycle.reported = spelled(&format!("{field}.cycle"), given, &CYCLES)?;
    }
    if let Some(given) = shell.extrapolation.as_deref() {
        cycle.extrapolation = spelled(&format!("{field}.extrapolation"), given, &EXTRAPOLATIONS)?;
    }
    if let Some(given) = shell.ensemble.as_deref() {
        cycle.ensemble = spelled(&format!("{field}.ensemble"), given, &ENSEMBLES)?;
    }
    if let Some(molarity) = shell.solvent_molarity {
        if !(molarity.is_finite() && molarity > 0.0) {
            return Err(invalid(
                &format!("{field}.solvent_molarity"),
                format!("a positive finite molarity in mol/L; got {molarity}"),
            ));
        }
        cycle.solvent_molarity = molarity;
    }
    Ok(Resolved {
        placement: placement::Settings {
            max_waters: waters as usize,
            candidates: candidates as usize,
            seed: shell.seed.unwrap_or(0),
            ..placement::Settings::default()
        },
        cycle,
    })
}

/// The block written back fully resolved.
pub(crate) fn canonical(resolved: &Resolved) -> ExplicitShellSpec {
    ExplicitShellSpec {
        max_waters: u32::try_from(resolved.placement.max_waters).ok(),
        candidates: u32::try_from(resolved.placement.candidates).ok(),
        seed: Some(resolved.placement.seed),
        cycle: Some(name_of(&CYCLES, resolved.cycle.reported).to_owned()),
        extrapolation: Some(name_of(&EXTRAPOLATIONS, resolved.cycle.extrapolation).to_owned()),
        ensemble: Some(name_of(&ENSEMBLES, resolved.cycle.ensemble).to_owned()),
        solvent_molarity: Some(resolved.cycle.solvent_molarity),
    }
}

/// One species the scheme computed.
#[derive(Debug, Clone)]
struct Species {
    /// Its record: gas-phase free energy at the continuum geometry and the
    /// fixed-concentration solvation free energy.
    record: AnswerSpeciesSpec,
    /// The structure reached.
    molecule: Molecule,
    /// Its continuum single point, whose field the placement's potential
    /// is taken from.
    single_point: JobSpec,
    /// Run ids of its three jobs.
    runs: Vec<String>,
    /// The frequencies job and its result, for the solute's own record.
    frequencies_job: JobSpec,
    frequencies: CalcResult,
    /// The continuum single point's level.
    level: String,
    /// Its gas-phase and solvated energies.
    gas: f64,
    solvated: f64,
}

/// Species computed in this job, by the content hash of their optimisation.
#[derive(Debug, Default)]
pub(crate) struct Cache {
    species: BTreeMap<String, Species>,
}

/// An ordinary job at `mol` for `prop`, at the entry's level, in the
/// answer's continuum.
fn job(
    entry: &AnswerComputedSpeciesSpec,
    model: &AnswerSolvationModelSpec,
    mol: MoleculeSpec,
    prop: &str,
) -> Result<JobSpec> {
    let mut job = JobSpec::from_json(r#"{"mol":{"geom":""}}"#)?;
    job.mol = mol;
    job.method = entry.method.clone();
    job.engine = entry.engine.clone();
    job.method.solvent.clone_from(&model.solvent);
    job.method.dielectric = Some(model.dielectric);
    job.method.cavity.clone_from(&model.cavity);
    job.method.continuum.clone_from(&model.continuum);
    prop.clone_into(&mut job.task.prop);
    Ok(job)
}

/// The jobs a plan checks for an entry with a shell: the solute's
/// optimisation and frequencies in the continuum.
///
/// # Errors
/// As [`JobSpec::from_json`].
pub(crate) fn stand_ins(
    entry: &AnswerComputedSpeciesSpec,
    model: &AnswerSolvationModelSpec,
) -> Result<Vec<JobSpec>> {
    let mut frequencies = job(entry, model, entry.mol.clone(), "frequencies")?;
    frequencies.engine.thermo = Some(conditions(entry));
    Ok(vec![
        job(entry, model, entry.mol.clone(), "optimize")?,
        frequencies,
    ])
}

fn conditions(entry: &AnswerComputedSpeciesSpec) -> ThermoSpec {
    ThermoSpec {
        temperature: Some(
            entry
                .temperature
                .unwrap_or(super::computed::DEFAULT_TEMPERATURE),
        ),
        pressure: Some(entry.pressure.unwrap_or(super::computed::DEFAULT_PRESSURE)),
        ..ThermoSpec::default()
    }
}

fn ran(ctx: &Ctx, label: &str, what: &str, job: &JobSpec) -> Result<CalcResult> {
    ctx.check_cancelled()?;
    let result = crate::execute(ctx, job)?;
    if result.status == Status::Fail || result.error.is_some() {
        return Err(invalid(
            &format!("explicit_shell.{label}"),
            format!(
                "the {what} job (run {}) failed: {}",
                result.run.id,
                result
                    .error
                    .as_ref()
                    .map_or_else(|| "no error recorded".to_owned(), ToString::to_string)
            ),
        ));
    }
    Ok(result)
}

/// The geometry text of `mol`, positions in Bohr.
fn geometry(mol: &Molecule) -> Result<String> {
    let symbols = mol
        .atoms
        .iter()
        .map(|a| qemicore_mol::element::symbol(a.z).map(str::to_owned))
        .collect::<Result<Vec<_>>>()?;
    let positions: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    Ok(crate::graph::geometry_text(&symbols, &positions))
}

/// One species' three jobs and its record, from the cache when this level
/// has computed it already.
fn species(
    ctx: &Ctx,
    entry: &AnswerComputedSpeciesSpec,
    model: &AnswerSolvationModelSpec,
    label: &str,
    start: &Molecule,
    cache: &mut Cache,
) -> Result<Species> {
    let mol = MoleculeSpec {
        geom: geometry(start)?,
        charge: start.charge,
        mult: start.multiplicity,
        format: Some("xyz".into()),
    };
    let optimize = job(entry, model, mol, "optimize")?;
    let key = optimize.content_hash()?.short();
    if let Some(found) = cache.species.get(&key) {
        let mut found = found.clone();
        label.clone_into(&mut found.record.label);
        return Ok(found);
    }
    let optimized = ran(ctx, label, "optimisation", &optimize)?;
    let block = optimized
        .opt
        .as_ref()
        .filter(|block| block.converged)
        .ok_or_else(|| {
            invalid(
                &format!("explicit_shell.{label}"),
                format!(
                    "the optimisation (run {}) did not converge to a structure",
                    optimized.run.id
                ),
            )
        })?;
    let reached = MoleculeSpec {
        geom: crate::graph::geometry_text(&block.symbols, &block.geometry),
        charge: start.charge,
        mult: start.multiplicity,
        format: Some("xyz".into()),
    };
    let mut frequencies_job = job(entry, model, reached.clone(), "frequencies")?;
    frequencies_job.engine.thermo = Some(conditions(entry));
    let frequencies = ran(ctx, label, "frequencies", &frequencies_job)?;
    let single_point = job(entry, model, reached, "energy")?;
    let single = ran(ctx, label, "continuum single point", &single_point)?;
    let solvation = single.solvation.as_ref().ok_or_else(|| QError::Internal {
        location: "answers::cluster".into(),
        message: format!("the continuum single point of {label:?} carries no solvation block"),
    })?;
    let mut record = super::species_from_result(&frequencies, label, None, None).map_err(
        |error| match error {
            QError::InvalidInput { message, .. } => {
                invalid(&format!("explicit_shell.{label}"), message)
            }
            other => other,
        },
    )?;
    // The gas-phase free energy at the continuum geometry: the single
    // point's gas-phase field with the continuum Hessian's thermal terms.
    record.electronic_energy = solvation.energy_gas;
    record.run_id = Some(format!("{}+{}", frequencies.run.id, single.run.id));
    record.solvation = Some(AnswerSolvationSpec {
        free_energy: solvation.free_energy_electrostatic,
        convention: "fixed_concentration".into(),
        pressure: None,
        molarity: None,
        terms: single
            .unc
            .terms
            .iter()
            .map(|term| AnswerTermSpec {
                id: None,
                term: term.clone(),
                effect: None,
            })
            .collect(),
        omitted: single.unc.omitted.clone(),
    });
    let molecule = crate::settings::molecule_of(&frequencies_job)?;
    let found = Species {
        record,
        molecule,
        single_point,
        runs: vec![
            optimized.run.id.clone(),
            frequencies.run.id.clone(),
            single.run.id.clone(),
        ],
        frequencies_job,
        level: single.plan.level.clone(),
        gas: solvation.energy_gas,
        solvated: solvation.energy_solvated,
        frequencies,
    };
    cache.species.insert(key, found.clone());
    Ok(found)
}

/// A candidate species, or `None` with a warning when its jobs fail or it is
/// not a minimum; cancellation propagates.
#[allow(
    clippy::too_many_arguments,
    reason = "species' inputs plus the warning list"
)]
fn candidate(
    ctx: &Ctx,
    entry: &AnswerComputedSpeciesSpec,
    model: &AnswerSolvationModelSpec,
    label: &str,
    start: &Molecule,
    cache: &mut Cache,
    warnings: &mut Vec<String>,
) -> Result<Option<Species>> {
    match species(ctx, entry, model, label, start, cache) {
        Ok(found) => Ok(Some(found)),
        Err(error) if error.code() == "CANCELLED" => Err(error),
        Err(error) => {
            warnings.push(format!("CLUSTER_CANDIDATE_DROPPED: {label}: {error}"));
            Ok(None)
        }
    }
}

/// One rigid water at the origin, as a molecule.
fn lone_water() -> Result<Molecule> {
    let [o, h1, h2] = placement::water(
        Point {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    );
    let text = crate::graph::geometry_text(
        &["O".into(), "H".into(), "H".into()],
        &[[o.x, o.y, o.z], [h1.x, h1.y, h1.z], [h2.x, h2.y, h2.z]],
    );
    let spec = JobSpec::from_json(
        &serde_json::json!({"mol": {"geom": text, "format": "xyz"}}).to_string(),
    )?;
    crate::settings::molecule_of(&spec)
}

/// The arrangements of `shell` placed around `species`.
fn placed(
    ctx: &Ctx,
    species: &Species,
    settings: &placement::Settings,
) -> Result<placement::Placement> {
    placement::run(
        ctx,
        &species.molecule,
        |points: &[Point]| {
            let raw: Vec<[f64; 3]> = points.iter().map(|p| [p.x, p.y, p.z]).collect();
            crate::environment::scf_potential(ctx, &species.single_point, &raw)
        },
        settings,
    )
}

/// The record of an entry with an explicit shell, its provenance, and its
/// solute's frequencies job.
///
/// # Errors
/// Cancellation; a solute or water job's own refusal or failure; a shell
/// size left without a candidate; the cycles' refusals.
#[allow(
    clippy::too_many_lines,
    reason = "the species in the order they run, then the cycles and the record"
)]
pub(crate) fn compute(
    ctx: &Ctx,
    entry: &AnswerComputedSpeciesSpec,
    model: &AnswerSolvationModelSpec,
    resolved: &Resolved,
    cache: &mut Cache,
) -> Result<super::computed::Computed> {
    let field = format!("answer.computed.{}", entry.label);
    let mut warnings = Vec::new();
    let start = crate::settings::molecule_of(&job(entry, model, entry.mol.clone(), "energy")?)?;
    let solute = species(ctx, entry, model, &entry.label, &start, cache)?;
    let water = species(ctx, entry, model, "W", &lone_water()?, cache)?;
    let around_solute = placed(ctx, &solute, &resolved.placement)?;
    let water_settings = placement::Settings {
        max_waters: resolved.placement.max_waters.saturating_sub(1).max(1),
        ..resolved.placement
    };
    let around_water = (resolved.placement.max_waters >= 2)
        .then(|| placed(ctx, &water, &water_settings))
        .transpose()?;
    let mut runs = vec![
        ClusterRunInfo {
            label: entry.label.clone(),
            runs: solute.runs.clone(),
            solvation_free_energy: solute.solvated - solute.gas,
        },
        ClusterRunInfo {
            label: "W".into(),
            runs: water.runs.clone(),
            solvation_free_energy: water.solvated - water.gas,
        },
    ];
    let mut shells = Vec::new();
    for n in 1..=resolved.placement.max_waters {
        let arrangements = around_solute
            .shells
            .iter()
            .find(|s| s.n == n)
            .map(|s| s.arrangements.clone())
            .unwrap_or_default();
        let mut clusters = Vec::new();
        for (k, arrangement) in arrangements.iter().enumerate() {
            let label = format!("{}·W{n}#{}", entry.label, k + 1);
            if let Some(found) = candidate(
                ctx,
                entry,
                model,
                &label,
                &arrangement.molecule,
                cache,
                &mut warnings,
            )? {
                runs.push(ClusterRunInfo {
                    label: label.clone(),
                    runs: found.runs.clone(),
                    solvation_free_energy: found.solvated - found.gas,
                });
                clusters.push(super::solvated(&found.record, &[])?);
            }
        }
        if clusters.is_empty() {
            return Err(invalid(
                &field,
                format!(
                    "no placed {}·W{n} cluster reached a minimum in the continuum (placement \
                     gave {}); raise explicit_shell.candidates or lower max_waters",
                    entry.label,
                    arrangements.len()
                ),
            ));
        }
        let mut solvent_clusters = Vec::new();
        if n >= 2 {
            // W_n is W with n - 1 waters placed around it.
            let arrangements = around_water
                .as_ref()
                .and_then(|p| p.shells.iter().find(|s| s.n == n - 1))
                .map(|s| s.arrangements.clone())
                .unwrap_or_default();
            for (k, arrangement) in arrangements.iter().enumerate() {
                let label = format!("W{n}#{}", k + 1);
                if let Some(found) = candidate(
                    ctx,
                    entry,
                    model,
                    &label,
                    &arrangement.molecule,
                    cache,
                    &mut warnings,
                )? {
                    runs.push(ClusterRunInfo {
                        label: label.clone(),
                        runs: found.runs.clone(),
                        solvation_free_energy: found.solvated - found.gas,
                    });
                    solvent_clusters.push(super::solvated(&found.record, &[])?);
                }
            }
        }
        if n >= 2
            && solvent_clusters.is_empty()
            && resolved.cycle.reported != cycle::Reported::Monomer
        {
            return Err(invalid(
                &field,
                format!(
                    "no water cluster W{n} reached a minimum in the continuum, and the {} cycle \
                     needs one ({}); set explicit_shell.cycle = \"monomer\", raise \
                     explicit_shell.candidates, or lower max_waters",
                    name_of(&CYCLES, resolved.cycle.reported),
                    if warnings.is_empty() {
                        "placement gave no arrangement".to_owned()
                    } else {
                        warnings.join("; ")
                    }
                ),
            ));
        }
        shells.push(cycle::Shell {
            n: u32::try_from(n).unwrap_or(u32::MAX),
            clusters,
            solvent_clusters,
        });
    }
    let solute_record = super::solvated(&solute.record, &[])?;
    let water_record = super::solvated(&water.record, &[])?;
    let found = cycle::run(
        ctx,
        &cycle::Input {
            solute: &solute_record,
            solvent: &water_record,
            shells: &shells,
            settings: resolved.cycle,
        },
    )?;
    warnings.extend(
        found
            .warnings
            .iter()
            .map(|w| format!("{}: {}", w.code, w.message)),
    );
    let quantity = &found.solvation.free_energy;
    let mut record = solute.record.clone();
    record.role = (!entry.role.is_empty()).then(|| entry.role.clone());
    record.solvation = Some(AnswerSolvationSpec {
        free_energy: quantity.value,
        convention: "fixed_concentration".into(),
        pressure: None,
        molarity: None,
        terms: quantity
            .sources
            .iter()
            .map(|source| {
                let symmetric = (source.at_lower + source.at_upper).abs()
                    <= 1e-15 * source.at_upper.abs().max(1e-300);
                AnswerTermSpec {
                    id: Some(source.id.clone()),
                    term: source.as_error_term(),
                    effect: symmetric.then_some(source.at_upper),
                }
            })
            .collect(),
        omitted: {
            let mut omitted = quantity.omitted.clone();
            for statement in [
                super::computed::MODEL_OMISSION,
                super::computed::NON_ELECTROSTATIC_OMISSION,
            ] {
                if !omitted.iter().any(|o| o == statement) {
                    omitted.push(statement.to_owned());
                }
            }
            omitted
        },
    });
    let info = ClusterContinuumInfo {
        steps: found
            .steps
            .iter()
            .map(|step| ClusterStepInfo {
                n: step.n,
                monomer: step.monomer.solvation.value,
                cluster: step.cluster.as_ref().map(|c| c.solvation.value),
                reported: step.reported.value,
            })
            .collect(),
        increments: found.increments.clone(),
        extrapolation: format!("{:?}", found.extrapolation),
        convergence_term: found.convergence_term,
        converged: found.converged,
        estimate: found.estimate.value,
        estimate_minus: Some(found.estimate.minus).filter(|v| v.is_finite()),
        estimate_plus: Some(found.estimate.plus).filter(|v| v.is_finite()),
        convention: found.convention.clone(),
        runs,
        warnings,
    };
    Ok(super::computed::Computed {
        provenance: AnswerComputedRecord {
            optimize_run: solute.runs[0].clone(),
            frequencies_run: solute.runs[1].clone(),
            solvation_run: Some(solute.runs[2].clone()),
            level: solute.level.clone(),
            gas_energy: Some(solute.gas),
            solvated_energy: Some(solute.solvated),
            solvation_free_energy: Some(found.estimate.value),
            certificate_sigma: None,
            cluster_continuum: Some(info),
        },
        record,
        frequencies_job: solute.frequencies_job,
        frequencies: solute.frequencies,
    })
}
