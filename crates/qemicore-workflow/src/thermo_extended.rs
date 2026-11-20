//! The opt-in thermochemistry controls of a molecular frequency job beyond
//! the rigid-rotor/harmonic-oscillator conditions (`engine.thermo`):
//!
//! - `enthalpy`: the Li–Gomes–Sharada–Bell–Head-Gordon interpolation of a
//!   soft mode's energy ([`thermo::EnthalpyModel`]);
//! - `torsions`: automatic torsion detection
//!   ([`qemicore_opt::thermo::rotor::torsions`]), each torsion assigned a mode
//!   becoming one fresh rigid scan of the existing scan and replacement path;
//! - `solvation`: Garza's solvation entropy
//!   ([`qemicore_opt::thermo::solvation`]);
//! - `scale_table`: a published frequency scale factor by level of theory
//!   ([`qemicore_opt::thermo::scaling`]), its published spread propagated
//!   into `thermo.uncertainty`.
//!
//! # Where they apply
//!
//! The ordinary all-electron molecular frequency job only. On the X2C, ECP,
//! periodic, retained-interaction and isotope-spectrum routes each member is
//! refused by name, as is any member beside the supplied or explicit rotor
//! models it would conflict with. Absent, nothing here runs and the job
//! keeps its identity; present, each is written back resolved (the enthalpy
//! only when it is not the harmonic default, so an explicit `"harmonic"` and
//! an absent member are one job).

use qemicore_common::ctx::Ctx;
use qemicore_common::error::Warning;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::schema::hessian::ThermoUncertaintyBlock;
use qemicore_common::schema::job::{JobSpec, ThermoSpec};
use qemicore_common::schema::result::{NormalModesBlock, ThermoBlock};
use qemicore_common::schema::rotor::scan::RotorScanSpec;
use qemicore_common::schema::thermo_extended::{
    RejectedBondInfo, RotorScanTemplate, ScaleTableBlock, ScaleTableSpec, SolvationEntropyBlock,
    SolvationEntropySpec, TorsionDetectionSpec, TorsionInfo, TorsionPlanBlock,
};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_opt::thermo::{self, rotor::torsions, scaling, solvation};
use qemicore_opt::vibrations::uncertainty::{Propagated, ThermoUncertainty};
use qemicore_opt::vibrations::{NormalMode, Vibrations};

/// Source of the scale-factor terms summed in quadrature over modes.
pub const SCALE_SIGMA_SOURCE: &str = "frequency scale factor (engine.thermo.scale_table): the source's published per-frequency spread after scaling, propagated through d(ZPE, U, H, S, G)/d(nu) in quadrature over modes (independent residuals); a ZPVE RMSD enters ZPE, H and G directly; heuristic, the benchmark's statistics applied to this molecule, NOT calibrated for it";
/// Source of the scale-factor terms summed linearly over modes.
pub const SCALE_BOUND_SOURCE: &str = "frequency scale factor (engine.thermo.scale_table): the source's published per-frequency spread after scaling, propagated through d(ZPE, U, H, S, G)/d(nu) and summed linearly over modes (fully correlated residuals, the conservative figure); heuristic, NOT calibrated for this molecule";

/// Spellings of [`thermo::EnthalpyModel`].
const ENTHALPY: [(&str, thermo::EnthalpyModel); 3] = [
    ("harmonic", thermo::EnthalpyModel::Harmonic),
    ("head-gordon", thermo::EnthalpyModel::HeadGordon),
    (
        "head-gordon-undamped-zpe",
        thermo::EnthalpyModel::HeadGordonUndampedZpe,
    ),
];

/// Spellings of [`solvation::Cavity`].
const CAVITY: [(&str, solvation::Cavity); 2] = [
    (
        "permittivity-expansion",
        solvation::Cavity::PermittivityExpansion,
    ),
    ("permittivity", solvation::Cavity::Permittivity),
];

/// Spellings of [`scaling::Source`].
const SOURCES: [(&str, scaling::Source); 2] = [
    ("cccbdb", scaling::Source::Cccbdb),
    (
        "kesharwani-brauer-martin-2015",
        scaling::Source::KesharwaniBrauerMartin2015,
    ),
];

/// Built-in solvent geometries: water at its experimental equilibrium
/// structure (`r_e(OH) = 0.9572 Å`, `θ_e = 104.52°`; Hoy, Mills and Strey,
/// Mol. Phys. 24, 1265 (1972), as listed by NIST CCCBDB), and the noble
/// gases, whose geometry is one atom. Every other solvent of Garza's table
/// needs `solvent_geom`.
fn built_in_solvent(name: &str) -> Option<String> {
    let atom = |symbol: &str| format!("{symbol} 0 0 0");
    match name {
        "water" => {
            let r = 0.9572_f64;
            let half = 104.52_f64.to_radians() / 2.0;
            let (x, z) = (r * half.sin(), r * half.cos());
            Some(format!(
                "O 0 0 0\nH {x:.10} 0 {z:.10}\nH {:.10} 0 {z:.10}",
                -x
            ))
        }
        "he" => Some(atom("He")),
        "ne" => Some(atom("Ne")),
        "ar" => Some(atom("Ar")),
        "kr" => Some(atom("Kr")),
        "xe" => Some(atom("Xe")),
        _ => None,
    }
}

fn invalid(member: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("engine.thermo.{member}"),
        message: message.into(),
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The members this module reads, present on the job.
fn members(thermo: &ThermoSpec) -> Vec<&'static str> {
    let mut out = Vec::new();
    if thermo.enthalpy.is_some() {
        out.push("enthalpy");
    }
    if thermo.torsions.is_some() {
        out.push("torsions");
    }
    if thermo.solvation.is_some() {
        out.push("solvation");
    }
    if thermo.scale_table.is_some() {
        out.push("scale_table");
    }
    out
}

/// The enthalpy model a block names.
///
/// # Errors
/// [`QError::InvalidInput`] for an unknown spelling.
pub(crate) fn enthalpy_model(thermo: &ThermoSpec) -> Result<thermo::EnthalpyModel> {
    let Some(given) = thermo.enthalpy.as_deref() else {
        return Ok(thermo::EnthalpyModel::Harmonic);
    };
    ENTHALPY
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(given.trim()))
        .map(|(_, model)| *model)
        .ok_or_else(|| {
            invalid(
                "enthalpy",
                format!(
                    "expected one of {}; got {given:?}",
                    ENTHALPY.map(|(n, _)| n).join(", ")
                ),
            )
        })
}

/// The canonical spelling of an enthalpy model; `None` for the harmonic
/// default, which the document leaves out.
pub(crate) fn enthalpy_name(model: thermo::EnthalpyModel) -> Option<String> {
    (model != thermo::EnthalpyModel::Harmonic).then(|| {
        ENTHALPY
            .iter()
            .find(|(_, m)| *m == model)
            .map_or("harmonic", |(n, _)| n)
            .to_owned()
    })
}

/// The door: every member on a job it does not apply to is refused by name,
/// at the plan and the run alike, and every member's values are checked.
///
/// # Errors
/// [`QError::Unsupported`] naming the member and the route, and
/// [`QError::InvalidInput`] naming the member for a value out of range.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(thermo) = spec.engine.thermo.as_ref() else {
        return Ok(());
    };
    let present = members(thermo);
    let Some(first) = present.first() else {
        return Ok(());
    };
    // `engine.thermo` itself is refused off frequency jobs elsewhere.
    if spec.task.prop != "frequencies" {
        return Ok(());
    }
    for (route, taken) in [
        (
            "an X2C Hamiltonian or explicit nuclear model",
            crate::x2c::requested(spec),
        ),
        ("an effective core potential", crate::ecp::requested(spec)),
        ("a periodic cell", crate::periodic::requested(spec)),
        (
            "a retained interaction (engine.interaction)",
            crate::interaction::requested(spec),
        ),
        (
            "an isotope spectrum",
            crate::isotope_spectrum::requested(spec),
        ),
    ] {
        if taken {
            return Err(refuse(
                format!("engine.thermo.{first} on a frequency job with {route}"),
                "the extended thermochemistry (enthalpy, torsions, solvation, scale_table) is \
                 wired on the ordinary all-electron molecular frequency job only; drop the member",
            ));
        }
    }
    // An explicit "harmonic" is the default and one job with an absent member
    // (`enthalpy_name`), so it conflicts with nothing.
    let damped_enthalpy = enthalpy_model(thermo)? != thermo::EnthalpyModel::Harmonic;
    let explicit_rotors = thermo.rotors.as_ref().is_some_and(|r| !r.is_empty())
        || thermo.rotor_scans.as_ref().is_some_and(|r| !r.is_empty());
    for member in ["enthalpy", "solvation", "scale_table"] {
        if member == "enthalpy" && !damped_enthalpy {
            continue;
        }
        if present.contains(&member) && (explicit_rotors || thermo.torsions.is_some()) {
            return Err(refuse(
                format!("engine.thermo.{member} beside hindered rotors"),
                "the enthalpy model, the solvation entropy and the tabulated scale factor are \
                 applied to the rigid-rotor/harmonic-oscillator thermochemistry; the rotor \
                 routes assemble their own. Drop the member or the rotors",
            ));
        }
    }
    if let Some(block) = thermo.torsions.as_deref() {
        if explicit_rotors || thermo.rotor_matching.is_some() || thermo.rotor_counting.is_some() {
            return Err(invalid(
                "torsions",
                "selects and assigns the rotors itself; it is refused beside explicit rotors, \
                 rotor_scans, rotor_matching and rotor_counting",
            ));
        }
        if !crate::frequency_response::requested(spec) {
            return Err(refuse(
                "automatic hindered rotors (engine.thermo.torsions) on a finite-difference \
                 frequency job"
                    .into(),
                "the fresh rotor scans they feed run on the native analytic frequency route; set \
                 engine.hessian_response = \"analytic\"",
            ));
        }
        torsion_settings(block)?;
        if let Some(synthesized) = synthesized(&Ctx::new(), spec)? {
            crate::rotor_jobs::scans::validate_request(&synthesized)?;
        }
    }
    if let Some(block) = thermo.solvation.as_ref() {
        solvation_controls(block)?;
    }
    if let Some(block) = thermo.scale_table.as_ref() {
        for (name, present) in [
            ("frequency_scale", thermo.frequency_scale.is_some()),
            ("zpe_scale", thermo.zpe_scale.is_some()),
            ("thermal_scale", thermo.thermal_scale.is_some()),
            ("entropy_scale", thermo.entropy_scale.is_some()),
        ] {
            if present {
                return Err(invalid(
                    name,
                    "the tabulated factor (engine.thermo.scale_table) sets the scales; an \
                     explicit scale beside it is refused. Drop one",
                ));
            }
        }
        scale_entry(spec, block)?;
    }
    Ok(())
}

fn torsion_settings(block: &TorsionDetectionSpec) -> Result<torsions::Settings> {
    let mut settings = torsions::Settings::default();
    if let Some(v) = block.include_methyl_like {
        settings.include_methyl_like = v;
    }
    if let Some(v) = block.include_terminal_hydrogen {
        settings.include_terminal_hydrogen = v;
    }
    if let Some(v) = block.min_overlap {
        if !(v.is_finite() && v > 0.0 && v <= 1.0) {
            return Err(invalid(
                "torsions.min_overlap",
                format!("expected a squared overlap in (0, 1]; got {v:e}"),
            ));
        }
        settings.min_overlap = v;
    }
    if let Some(v) = block.max_wavenumber {
        if !(v.is_finite() && v > 0.0) {
            return Err(invalid(
                "torsions.max_wavenumber",
                format!("expected a positive wavenumber in cm^-1; got {v:e}"),
            ));
        }
        settings.max_wavenumber = v;
    }
    Ok(settings)
}

/// One scan from the template for one torsion.
fn scan(
    template: &RotorScanTemplate,
    torsion: &torsions::Torsion,
    bonds: &[[usize; 3]],
    mode: usize,
    symmetry: u32,
) -> RotorScanSpec {
    RotorScanSpec {
        relaxation: None,
        mode: Some(mode),
        axis: torsion.axis,
        bonds: bonds.to_vec(),
        formal_charges: if torsion.formal_charges.iter().all(|q| *q == 0) {
            Vec::new()
        } else {
            torsion.formal_charges.clone()
        },
        grids: template.grids.clone(),
        potential_harmonics: template.potential_harmonics,
        inertia_harmonics: template.inertia_harmonics,
        symmetry: Some(symmetry),
        fit_tolerance_hartree: template.fit_tolerance_hartree,
        inertia_fit_tolerance: template.inertia_fit_tolerance,
        potential_tolerance_hartree: template.potential_tolerance_hartree,
        inertia_tolerance: template.inertia_tolerance,
        cutoffs: template.cutoffs.clone(),
        quadrature_points: template.quadrature_points,
        quadrature_energy_tolerance_hartree: template.quadrature_energy_tolerance_hartree,
        quadrature_overlap_tolerance: template.quadrature_overlap_tolerance,
        tolerances: template.tolerances,
    }
}

fn with_scans(spec: &JobSpec, scans: Vec<RotorScanSpec>) -> JobSpec {
    let mut out = spec.clone();
    if let Some(thermo) = out.engine.thermo.as_mut() {
        thermo.torsions = None;
        thermo.rotor_scans = Some(scans);
    }
    out
}

/// The job as the plan prices it: one scan per detected torsion whose top
/// symmetry resolved (at most the scan path's eight), with placeholder mode
/// indices, since the assignment needs the normal modes the run computes.
/// `None` when no torsion qualifies.
///
/// # Errors
/// The detection's refusals.
pub(crate) fn synthesized(ctx: &Ctx, spec: &JobSpec) -> Result<Option<JobSpec>> {
    let Some(thermo) = spec.engine.thermo.as_ref() else {
        return Ok(None);
    };
    let Some(block) = thermo.torsions.as_deref() else {
        return Ok(None);
    };
    let mol = crate::settings::molecule_of(spec)?;
    let settings = torsion_settings(block)?;
    let detection = torsions::detect(ctx, &mol, thermo.masses_u.as_deref(), &settings)?;
    let scans: Vec<RotorScanSpec> = detection
        .torsions
        .iter()
        .filter_map(|t| t.symmetry_number.map(|s| (t, s)))
        .take(8)
        .enumerate()
        .map(|(i, (t, s))| scan(&block.scan, t, &detection.bonds, i, s))
        .collect();
    Ok((!scans.is_empty()).then(|| with_scans(spec, scans)))
}

/// Whether the job asks for automatic torsions.
pub(crate) fn torsions_requested(spec: &JobSpec) -> bool {
    spec.engine
        .thermo
        .as_ref()
        .is_some_and(|t| t.torsions.is_some())
}

fn kind_name(kind: torsions::Kind) -> &'static str {
    match kind {
        torsions::Kind::General => "general",
        torsions::Kind::MethylLike => "methyl-like",
        torsions::Kind::TerminalHydrogen => "terminal-hydrogen",
    }
}

fn decision_name(decision: torsions::Decision) -> &'static str {
    match decision {
        torsions::Decision::Replace => "replace",
        torsions::Decision::BelowOverlap => "below-overlap",
        torsions::Decision::AboveWavenumber => "above-wavenumber",
        torsions::Decision::Imaginary => "imaginary",
        torsions::Decision::ModeTaken => "mode-taken",
    }
}

fn rejection_name(reason: torsions::Rejection) -> &'static str {
    match reason {
        torsions::Rejection::Ring => "ring",
        torsions::Rejection::Terminal => "terminal",
        torsions::Rejection::Linear => "linear",
        torsions::Rejection::MultipleBond => "multiple-bond",
        torsions::Rejection::KindDisabled => "kind-disabled",
    }
}

/// The normal modes of an analytic frequency block as the torsion
/// assignment takes them.
fn vibrations(wavenumbers: &[f64], modes: &NormalModesBlock) -> Result<Vibrations> {
    if modes.modes.len() != wavenumbers.len() {
        return Err(QError::Internal {
            location: "thermo_extended::vibrations".into(),
            message: "the normal modes do not match the wavenumbers".into(),
        });
    }
    Ok(Vibrations {
        wavenumbers: wavenumbers.to_vec(),
        normal_modes: modes
            .modes
            .iter()
            .map(|m| NormalMode {
                displacements: m.displacements.clone(),
                reduced_mass: m.reduced_mass_u,
            })
            .collect(),
        imaginary: wavenumbers.iter().filter(|w| **w < 0.0).count(),
        rigid: Vec::new(),
        zero_point_energy: 0.0,
    })
}

/// The automatic torsions of a job: detect, assign, scan every torsion
/// assigned a mode through the existing scan and replacement path, and
/// report the plan. With no torsion to scan, the plain thermochemistry runs
/// (`plain`), with the plan beside it.
///
/// # Errors
/// The detection's and the scan path's refusals.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the thermochemistry's own inputs passed through; detection, assignment, scans and the plan read in sequence"
)]
pub(crate) fn evaluate_torsions(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    wavenumbers: &[f64],
    normal_modes: Option<&NormalModesBlock>,
    conditions: thermo::Conditions,
    molecular_energy: f64,
    warnings: &mut Vec<Warning>,
    plain: impl FnOnce(&mut Vec<Warning>) -> Result<ThermoBlock>,
) -> Result<ThermoBlock> {
    let thermo = spec
        .engine
        .thermo
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "thermo_extended::evaluate_torsions".into(),
            message: "torsions dispatched without engine.thermo".into(),
        })?;
    let block = thermo.torsions.as_deref().ok_or_else(|| QError::Internal {
        location: "thermo_extended::evaluate_torsions".into(),
        message: "torsions dispatched without their block".into(),
    })?;
    let modes = normal_modes.ok_or_else(|| QError::Internal {
        location: "thermo_extended::evaluate_torsions".into(),
        message: "automatic torsions reached a frequency block without normal modes".into(),
    })?;
    let settings = torsion_settings(block)?;
    let plan = torsions::run(
        ctx,
        mol,
        thermo.masses_u.as_deref(),
        &vibrations(wavenumbers, modes)?,
        &settings,
    )?;
    let mut scans = Vec::new();
    let mut infos = Vec::new();
    for assignment in &plan.assignments {
        let torsion = &plan.detection.torsions[assignment.torsion];
        let mut decision = decision_name(assignment.decision);
        if assignment.decision == torsions::Decision::Replace
            && let Some(mode) = assignment.mode
        {
            if let Some(symmetry) = torsion.symmetry_number {
                scans.push(scan(
                    &block.scan,
                    torsion,
                    &plan.detection.bonds,
                    mode,
                    symmetry,
                ));
            } else {
                decision = "symmetry-unresolved";
                warnings.push(Warning {
                    code: "THERMO_TORSION_NOT_SCANNED".into(),
                    severity: qemicore_common::error::Severity::Warning,
                    stage: "thermo".into(),
                    message: format!(
                        "the torsion about atoms {:?} carries mode {mode} but the symmetry \
                         of a top could not be resolved, so its divisor is unknown; the mode \
                         stays harmonic. Name it as an explicit rotor scan with its symmetry",
                        torsion.axis
                    ),
                });
            }
        }
        infos.push(TorsionInfo {
            axis: torsion.axis,
            moving_atoms: torsion.moving_atoms.clone(),
            kind: kind_name(torsion.kind).to_owned(),
            symmetry_number: torsion.symmetry_number,
            reduced_inertia_au: torsion.reduced_inertia_au,
            decision: decision.to_owned(),
            mode: assignment.mode,
            leading: assignment.leading.clone(),
            captured: assignment.captured,
        });
    }
    let mut scanned_modes: Vec<usize> = scans.iter().filter_map(|s| s.mode).collect();
    scanned_modes.sort_unstable();
    let report = TorsionPlanBlock {
        bonds: plan.detection.bonds.clone(),
        torsions: infos,
        rejected: plan
            .detection
            .rejected
            .iter()
            .map(|r| RejectedBondInfo {
                atoms: r.atoms,
                reason: rejection_name(r.reason).to_owned(),
            })
            .collect(),
        scanned_modes,
    };
    let mut result = if scans.is_empty() {
        plain(warnings)?
    } else {
        let mut scanned = with_scans(spec, scans);
        let resolved = crate::rotor_jobs::scans::resolve(&scanned)?;
        if let Some(t) = scanned.engine.thermo.as_mut() {
            t.rotor_scans = resolved;
        }
        crate::rotor_jobs::scans::evaluate(
            ctx,
            &scanned,
            mol,
            wavenumbers,
            normal_modes,
            conditions,
            molecular_energy,
            warnings,
        )?
    };
    result.torsions = Some(Box::new(report));
    Ok(result)
}

/// Resolved solvation controls.
struct SolvationControls {
    solvent: &'static solvation::TabulatedSolvent,
    geometry: String,
    built_in: bool,
    settings: solvation::Settings,
}

fn solvation_controls(block: &SolvationEntropySpec) -> Result<SolvationControls> {
    let name = block.solvent.as_deref().ok_or_else(|| {
        invalid(
            "solvation.solvent",
            "name the solvent of Garza's table (an implicit-solvent job names its solvent only \
             by a dielectric constant)",
        )
    })?;
    let solvent = solvation::tabulated(name).ok_or_else(|| {
        invalid(
            "solvation.solvent",
            format!(
                "{name:?} is not in Garza's table; one of {}",
                solvation::SOLVENTS
                    .iter()
                    .map(|s| s.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    })?;
    let (geometry, built_in) = match (block.solvent_geom.as_ref(), built_in_solvent(solvent.name)) {
        (Some(geom), _) => (geom.clone(), false),
        (None, Some(geom)) => (geom, true),
        (None, None) => {
            return Err(invalid(
                "solvation.solvent_geom",
                format!(
                    "{} has no built-in geometry (only water and the noble gases do); give the \
                     solvent molecule's geometry for its van der Waals volume",
                    solvent.name
                ),
            ));
        }
    };
    let cavity = match block.cavity.as_deref() {
        None => solvation::Cavity::default(),
        Some(given) => CAVITY
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(given.trim()))
            .map(|(_, c)| *c)
            .ok_or_else(|| {
                invalid(
                    "solvation.cavity",
                    format!("expected permittivity-expansion or permittivity; got {given:?}"),
                )
            })?,
    };
    let concentration = match (block.concentration_molar, block.pure_liquid) {
        (Some(_), Some(true)) => {
            return Err(invalid(
                "solvation.concentration_molar",
                "a pure liquid has the concentration of the liquid; give one of \
                 concentration_molar and pure_liquid",
            ));
        }
        (_, Some(true)) => solvation::Concentration::PureLiquid,
        (Some(c), _) => {
            if !(c.is_finite() && c > 0.0) {
                return Err(invalid(
                    "solvation.concentration_molar",
                    format!("expected a positive molarity; got {c:e}"),
                ));
            }
            solvation::Concentration::Molar(c)
        }
        (None, _) => solvation::Concentration::default(),
    };
    let spacing = block
        .grid_spacing_bohr
        .unwrap_or(solvation::GRID_SPACING_BOHR);
    if !(spacing.is_finite() && (0.005..=0.5).contains(&spacing)) {
        return Err(invalid(
            "solvation.grid_spacing_bohr",
            format!("expected a spacing between 0.005 and 0.5 bohr; got {spacing:e}"),
        ));
    }
    let parsed = parse(&geometry).map_err(|error| {
        invalid(
            "solvation.solvent_geom",
            format!("the solvent geometry does not parse: {error}"),
        )
    })?;
    // The composition check of the library, here before anything runs.
    solvent
        .with_geometry(&Ctx::new(), &parsed, 0.5)
        .map_err(|error| invalid("solvation.solvent_geom", error.to_string()))?;
    Ok(SolvationControls {
        solvent,
        geometry,
        built_in,
        settings: solvation::Settings {
            cavity,
            concentration,
            grid_spacing_bohr: spacing,
        },
    })
}

fn parse(geometry: &str) -> Result<Molecule> {
    let format = qemicore_mol::io::Format::classify(geometry)?;
    qemicore_mol::io::parse(geometry, format, 0, 1)
}

/// Garza's solvation entropy on the gas-phase thermochemistry of `mol`,
/// when the job asks for it.
///
/// # Errors
/// The library's refusals.
pub(crate) fn solvation_block(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    gas: &thermo::Thermochemistry,
) -> Result<Option<SolvationEntropyBlock>> {
    let Some(block) = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.solvation.as_ref())
    else {
        return Ok(None);
    };
    let controls = solvation_controls(block)?;
    let solvent = controls.solvent.with_geometry(
        ctx,
        &parse(&controls.geometry)?,
        controls.settings.grid_spacing_bohr,
    )?;
    let found = solvation::run(ctx, mol, gas, &solvent, controls.settings)?;
    Ok(Some(SolvationEntropyBlock {
        solvent: controls.solvent.name.to_owned(),
        solvent_geometry: if controls.built_in {
            "built-in"
        } else {
            "solvent_geom"
        }
        .to_owned(),
        cavity_model: CAVITY
            .iter()
            .find(|(_, c)| *c == controls.settings.cavity)
            .map_or("permittivity-expansion", |(n, _)| n)
            .to_owned(),
        concentration_molar: match controls.settings.concentration {
            solvation::Concentration::Molar(c) => Some(c),
            solvation::Concentration::PureLiquid => None,
        },
        solvent_volume_bohr3: solvent.molecular_volume_bohr3,
        solute_volume_bohr3: found.solute_volume_bohr3,
        free_volume_bohr3: found.free_volume_bohr3,
        cavity_volume_bohr3: found.cavity_volume_bohr3,
        accessible_cavities: found.accessible_cavities,
        cavity_radius_bohr: found.cavity_radius_bohr,
        gyration_radius_bohr: found.gyration_radius_bohr,
        confined_rotation: found.confined_rotation,
        translational: found.translational,
        rotational: found.rotational,
        cavity: found.cavity,
        concentration: found.concentration,
        solvation_entropy: found.solvation_entropy,
        entropy: found.entropy,
        gibbs: found.gibbs,
    }))
}

/// The method a scale table is looked up by when the block names none: the
/// functional of a Kohn–Sham job, `HF` for a Hartree–Fock one, else the
/// method's own name.
fn default_method(spec: &JobSpec) -> String {
    if !spec.method.functional.trim().is_empty() {
        return spec.method.functional.trim().to_owned();
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if matches!(method.as_str(), "HF" | "RHF" | "UHF" | "ROHF" | "SCF") {
        "HF".to_owned()
    } else {
        spec.method.method.trim().to_owned()
    }
}

/// The table row a job's `scale_table` names.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member when nothing was transcribed
/// for the level, when two sources list it and none is named, for an unknown
/// source, and for a row without a fundamental factor.
pub(crate) fn scale_entry(
    spec: &JobSpec,
    block: &ScaleTableSpec,
) -> Result<&'static scaling::Entry> {
    let method = block.method.clone().unwrap_or_else(|| default_method(spec));
    let basis = block
        .basis
        .clone()
        .unwrap_or_else(|| spec.method.basis.clone());
    let wanted = block
        .source
        .as_deref()
        .map(|given| {
            SOURCES
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(given.trim()))
                .map(|(_, s)| *s)
                .ok_or_else(|| {
                    invalid(
                        "scale_table.source",
                        format!(
                            "expected one of {}; got {given:?}",
                            SOURCES.map(|(n, _)| n).join(", ")
                        ),
                    )
                })
        })
        .transpose()?;
    let rows: Vec<&'static scaling::Entry> = scaling::lookup(&method, &basis)
        .into_iter()
        .filter(|e| wanted.is_none_or(|s| e.source == s))
        .filter(|e| e.fundamental.is_some())
        .collect();
    match rows.as_slice() {
        [] => Err(invalid(
            "scale_table",
            format!(
                "no transcribed fundamental factor for {method}/{basis}{}; no factor is ever \
                 inferred. Name a tabulated level, or set engine.thermo.frequency_scale yourself",
                wanted.map_or(String::new(), |s| format!(" from {}", source_name(s)))
            ),
        )),
        [one] => Ok(one),
        several => Err(invalid(
            "scale_table.source",
            format!(
                "{method}/{basis} is listed by {}; name one as scale_table.source",
                several
                    .iter()
                    .map(|e| source_name(e.source))
                    .collect::<Vec<_>>()
                    .join(" and ")
            ),
        )),
    }
}

fn source_name(source: scaling::Source) -> &'static str {
    SOURCES
        .iter()
        .find(|(_, s)| *s == source)
        .map_or("cccbdb", |(n, _)| n)
}

/// The block written back for a resolved row.
pub(crate) fn canonical_scale(entry: &scaling::Entry) -> ScaleTableSpec {
    ScaleTableSpec {
        method: Some(entry.method.to_owned()),
        basis: Some(entry.basis.to_owned()),
        source: Some(source_name(entry.source).to_owned()),
    }
}

/// The thermochemical conditions with the tabulated factor applied, when the
/// job names one; `conditions` unchanged otherwise.
///
/// # Errors
/// As [`scale_entry`].
pub(crate) fn scaled_conditions(
    spec: &JobSpec,
    conditions: Option<thermo::Conditions>,
) -> Result<Option<thermo::Conditions>> {
    let Some(block) = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.scale_table.as_ref())
    else {
        return Ok(conditions);
    };
    conditions
        .map(|c| scale_entry(spec, block)?.conditions(c))
        .transpose()
}

fn uncertainty_text(entry: &scaling::Entry) -> String {
    let Some(factor) = entry.fundamental else {
        return String::new();
    };
    let spread = match factor.uncertainty {
        scaling::Uncertainty::Relative(u) => {
            format!("relative 1-sigma {u} of one scaled frequency")
        }
        scaling::Uncertainty::WavenumberRmsd(r) => format!("RMSD {r} cm^-1 per scaled frequency"),
        scaling::Uncertainty::ZeroPointRmsdKcalMol(r) => format!("ZPVE RMSD {r} kcal/mol"),
    };
    match entry.zero_point {
        Some(scaling::Factor {
            uncertainty: scaling::Uncertainty::ZeroPointRmsdKcalMol(r),
            ..
        }) => format!("{spread}; ZPVE RMSD {r} kcal/mol per molecule"),
        _ => spread,
    }
}

/// The tabulated factor's block and its propagated uncertainty, appended to
/// whatever `thermo.uncertainty` already holds (the Hessian's error bars).
///
/// # Errors
/// As [`scale_entry`] and [`scaling::propagate`].
pub(crate) fn finish_scale(
    spec: &JobSpec,
    wavenumbers: &[f64],
    conditions: &thermo::Conditions,
    block: &mut ThermoBlock,
) -> Result<()> {
    let Some(request) = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.scale_table.as_ref())
    else {
        return Ok(());
    };
    let entry = scale_entry(spec, request)?;
    let propagated = scaling::propagate(entry, wavenumbers, conditions)?;
    let terms = terms(&propagated);
    let target = block
        .uncertainty
        .get_or_insert_with(|| Box::new(empty_uncertainty()));
    target.zero_point_energy.extend(terms[0].clone());
    target.thermal_energy.extend(terms[1].clone());
    target.enthalpy.extend(terms[2].clone());
    target.entropy.extend(terms[3].clone());
    target.gibbs.extend(terms[4].clone());
    block.scale_table = Some(Box::new(ScaleTableBlock {
        method: entry.method.to_owned(),
        basis: entry.basis.to_owned(),
        source: source_name(entry.source).to_owned(),
        citation: entry.source.citation().to_owned(),
        frequency_scale: conditions.frequency_scale,
        zpe_scale: conditions.zpe_scale,
        uncertainty: uncertainty_text(entry),
    }));
    Ok(())
}

fn empty_uncertainty() -> ThermoUncertaintyBlock {
    ThermoUncertaintyBlock {
        zero_point_energy: Vec::new(),
        thermal_energy: Vec::new(),
        enthalpy: Vec::new(),
        entropy: Vec::new(),
        gibbs: Vec::new(),
        unresolved_modes: Vec::new(),
    }
}

fn terms(propagated: &ThermoUncertainty) -> [Vec<ErrorTerm>; 5] {
    let make = |p: &Propagated| {
        let mut out = Vec::new();
        if let Some(sigma) = p.sigma {
            let mut term =
                ErrorTerm::symmetric(TermKind::Method, sigma, ConfidenceBasis::Heuristic);
            term.source = Some(SCALE_SIGMA_SOURCE.into());
            out.push(term);
        }
        if let Some(bound) = p.bound {
            let mut term =
                ErrorTerm::symmetric(TermKind::Method, bound, ConfidenceBasis::Heuristic);
            term.source = Some(SCALE_BOUND_SOURCE.into());
            out.push(term);
        }
        out
    };
    [
        make(&propagated.zero_point_energy),
        make(&propagated.thermal),
        make(&propagated.enthalpy),
        make(&propagated.entropy),
        make(&propagated.gibbs),
    ]
}

/// Write the module's members back into a frequency job's canonical block.
///
/// # Errors
/// As [`scale_entry`].
pub(crate) fn canonicalize(spec: &JobSpec, thermo: &mut ThermoSpec) -> Result<()> {
    let Some(requested) = spec.engine.thermo.as_ref() else {
        return Ok(());
    };
    thermo.enthalpy = enthalpy_name(enthalpy_model(requested)?);
    thermo.torsions = requested.torsions.as_deref().map(|block| {
        let settings = torsion_settings(block).unwrap_or_default();
        Box::new(TorsionDetectionSpec {
            scan: block.scan.clone(),
            include_methyl_like: Some(settings.include_methyl_like),
            include_terminal_hydrogen: Some(settings.include_terminal_hydrogen),
            min_overlap: Some(settings.min_overlap),
            max_wavenumber: Some(settings.max_wavenumber),
        })
    });
    thermo.solvation = requested
        .solvation
        .as_ref()
        .map(|block| {
            solvation_controls(block).map(|c| SolvationEntropySpec {
                solvent: Some(c.solvent.name.to_owned()),
                solvent_geom: block.solvent_geom.clone(),
                cavity: CAVITY
                    .iter()
                    .find(|(_, cavity)| *cavity == c.settings.cavity)
                    .map(|(n, _)| (*n).to_owned()),
                concentration_molar: match c.settings.concentration {
                    solvation::Concentration::Molar(m) => Some(m),
                    solvation::Concentration::PureLiquid => None,
                },
                pure_liquid: Some(matches!(
                    c.settings.concentration,
                    solvation::Concentration::PureLiquid
                )),
                grid_spacing_bohr: Some(c.settings.grid_spacing_bohr),
            })
        })
        .transpose()?;
    thermo.scale_table = requested
        .scale_table
        .as_ref()
        .map(|block| scale_entry(spec, block).map(canonical_scale))
        .transpose()?;
    Ok(())
}

/// What the capabilities document says of these members.
pub(crate) fn capabilities() -> serde_json::Value {
    let torsion = torsions::Settings::default();
    serde_json::json!({
        "route": "the ordinary all-electron molecular frequency job; refused by name on X2C, ECP, periodic, retained-interaction and isotope-spectrum routes",
        "enthalpy": {"values": ENTHALPY.map(|(n, _)| n), "default": "harmonic", "identity": "written back only when not harmonic", "reference": "Li, Gomes, Sharada, Bell and Head-Gordon, J. Phys. Chem. C 119, 1840 (2015)"},
        "torsions": {
            "route": "native analytic frequency jobs (engine.hessian_response = \"analytic\"), as explicit rotor scans",
            "scan": "engine.thermo.torsions.scan: the numerical members of a rotor scan, shared by every generated scan",
            "defaults": {"include_methyl_like": torsion.include_methyl_like, "include_terminal_hydrogen": torsion.include_terminal_hydrogen, "min_overlap": torsion.min_overlap, "max_wavenumber_cm1": torsion.max_wavenumber},
            "result": "thermo.torsions: every torsion with its decision and leading overlaps, the rejected bonds, the scanned modes; scanned rotors in thermo.rotor_scans",
            "refused_beside": ["rotors", "rotor_scans", "rotor_matching", "rotor_counting"]
        },
        "solvation": {
            "model": "Garza, J. Chem. Theory Comput. 15, 3204 (2019): S_eps_alpha (default) or S_eps",
            "solvents": solvation::SOLVENTS.iter().map(|s| s.name).collect::<Vec<_>>(),
            "built_in_geometry": ["water", "he", "ne", "ar", "kr", "xe"],
            "concentration": "1 M default, or pure_liquid",
            "result": "thermo.solvation; the gas-phase block is unchanged beside it"
        },
        "scale_table": {
            "sources": SOURCES.map(|(n, _)| n),
            "rows": scaling::TABLE.len(),
            "default": "unscaled: nothing is applied unless asked",
            "uncertainty": "thermo.uncertainty gains Method/heuristic terms (quadrature and linear sums over modes)",
            "refused_beside": ["frequency_scale", "zpe_scale", "thermal_scale", "entropy_scale"]
        },
        "refused_beside_rotors": ["enthalpy", "solvation", "scale_table"]
    })
}
