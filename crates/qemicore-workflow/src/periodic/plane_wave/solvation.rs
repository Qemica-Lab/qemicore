//! The continuum solvent and the grand-canonical loop of a plane-wave job:
//! `cell.plane_wave.solvation` and `cell.plane_wave.fixed_potential`, the job
//! layer of `qemicore_pw::solvation` and `qemicore_pw::fixed_potential`.
//!
//! # What a solvated job computes
//!
//! The engine's self-consistent cycle with one more density functional,
//! `E_solv = E_el + (α + γ) S + β V` (the SCCS model of Andreussi, Dabo and
//! Marzari 2012), so the energy, forces and stress the job reports carry the
//! solvent terms, and `plane_wave.energies.solvation`, `forces.solvation` and
//! `stress.solvation` give their parts. The block `plane_wave.solvation` is
//! the decomposition re-evaluated at the converged density by
//! `qemicore_pw::solvation::run` (a cold solve to the full tolerance): the
//! electrostatic, cavitation and pressure–volume terms, the quantum surface
//! and volume, the solve's certificate, the electrolyte's charge, the
//! solvent's potential, the ionic overlap and, for an isolated boundary, the
//! point-countercharge correction. With `vacuum_reference = true` the same
//! cell is also converged in vacuum at the same settings and the block gives
//! `ΔG_solv = E_solv − E_vac` (plus that correction).
//!
//! # Uncertainty
//!
//! A solvated job's budget gains the Poisson solve's certificate as a
//! numeric term (one-sided: the iterate's electrostatic energy is low by at
//! most it — a bound without an electrolyte, an estimate with one, and the
//! term's basis says which) and names the continuum's model-form error,
//! which nothing here estimates, in `unc.omitted`. Both only on a solvated
//! job, so no budget recorded without the block changes.
//!
//! # What is refused, and where
//!
//! Every refusal follows from the document, except that of the isolated
//! boundary in a non-cubic cell, which follows from the structure and is
//! made by the door with it (`admit`); `plan` and `execute` refuse in the
//! same words. Refused: the dipole correction on a slab (the engine's
//! default there, so a solvated slab sets `dipole_correction = false`);
//! the isolated boundary with an electrolyte or on a slab; a non-collinear
//! ground state; every property but the energy, forces and stress,
//! relaxations, bands and densities of states (phonons and dielectric
//! response would need the generalised Poisson equation's linear response,
//! which the engine does not have); the accuracy contract's ladder; a
//! relaxation of the cell with a charge-asymmetric cavity, whose stress is
//! not derived. A fixed potential needs a solvent with an electrolyte, a
//! smearing and an unpolarised run, and computes the energy and forces.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        cell::{
            CellSpec, PlaneWaveElectrodeReference, PlaneWaveElectrolyteSpec,
            PlaneWaveFixedPotential, PlaneWaveFixedPotentialCycle, PlaneWaveFixedPotentialSpec,
            PlaneWaveSmearing, PlaneWaveSolvation, PlaneWaveSolvationAsymmetrySpec,
            PlaneWaveSolvationBoundary, PlaneWaveSolvationIsolated, PlaneWaveSolvationSpec,
            PlaneWaveSolvationVacuum, PlaneWaveSpec,
        },
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
    },
    units::HARTREE_PER_EV,
};
use qemicore_opt::answers::references;
use qemicore_pbc::Crystal;
use qemicore_pw::{
    fixed_potential::{self, GrandCanonical, Target},
    scf::{self, Ground, Settings, Spin},
    solvation::{
        self, Asymmetry, Boundary, Electrolyte, HARTREE_PER_BOHR2_PER_DYN_CM,
        HARTREE_PER_BOHR3_PER_GPA, Model, Response, Start,
    },
};
use serde_json::{Value, json};

use super::{Resolved, invalid, unsupported};

/// The job field of the continuum.
pub const FIELD: &str = "cell.plane_wave.solvation";
/// The job field of the grand-canonical loop.
pub const FIXED_FIELD: &str = "cell.plane_wave.fixed_potential";

/// The parameter sets `preset` names, with `(ε₀, ρ_min, ρ_max, α + γ in
/// dyn/cm, β in GPa)`: the numbers of `Model::water`, `water_cation`,
/// `water_anion` and `electrostatic(78.3)`, written in the job's units so
/// that the model built from them is the engine's preset to the bit.
pub const PRESETS: [(&str, [f64; 5]); 4] = [
    ("water", [78.3, 1e-4, 5e-3, 50.0, -0.35]),
    ("water_cation", [78.3, 2e-4, 3.5e-3, 5.0, 0.125]),
    ("water_anion", [78.3, 2.4e-3, 1.55e-2, 0.0, 0.45]),
    ("electrostatic", [78.3, 1e-4, 5e-3, 0.0, 0.0]),
];

/// The preset with no base values.
pub const CUSTOM: &str = "custom";

/// The spellings of `start`, the default first.
pub const STARTS: [&str; 2] = ["immediate", "delayed"];

/// The spellings of `electrolyte.response`, the default first.
pub const RESPONSES: [&str; 3] = ["linear", "nonlinear", "size_modified"];

/// The properties a solvated job computes.
pub const PROPERTIES: [&str; 5] = ["energy", "gradient", "optimize", "bands", "dos"];

/// The properties a fixed-potential job computes.
pub const FIXED_PROPERTIES: [&str; 2] = ["energy", "gradient"];

/// The properties a job with the vacuum reference computes.
pub const REFERENCE_PROPERTIES: [&str; 2] = ["energy", "gradient"];

/// The source of the Poisson certificate's term in a solvated job's budget.
pub const POISSON_TERM_SOURCE: &str = "continuum solvation: the generalised Poisson solve's \
    certificate at the converged density (qemicore_pw::solvation::run, cold solve to the full \
    tolerance); the electrostatic solvation energy of the iterate is low by at most this, a \
    bound without an electrolyte and an estimate with one";

/// What a solvated job's budget names and does not estimate.
pub const MODEL_FORM_OMISSION: &str = "continuum-solvation model-form error (SCCS dielectric \
    switch, quantum surface and volume, fitted on molecules in water against experiment): not \
    estimated; the fitted set's own mean absolute error is of order 1 kcal/mol for neutral \
    solutes and several kcal/mol for ions (Andreussi, Dabo and Marzari 2012; Dupont, \
    Andreussi and Marzari 2013)";

/// What a fixed-potential job's potentials are measured from.
pub const REFERENCE_STATEMENT: &str = "the electron potential is the Fermi level measured from \
    the mean electrostatic potential energy of an electron in the bulk electrolyte (the \
    solvent far field), and the electrode potential is minus it per elementary charge; neither \
    is against vacuum or a reference electrode. Reading the solvent far field as the vacuum \
    level, which a continuum without a solvent surface potential implies, and subtracting an \
    absolute electrode potential is a convention: cell.plane_wave.fixed_potential. \
    electrode_reference = \"she-kelly2006\" states it (4.28 V; the 4.44 V real potential \
    differs by water's surface potential, which the continuum leaves out)";

fn finite(value: f64) -> bool {
    value.is_finite()
}

/// The model `block` describes and its canonical spelling.
///
/// # Errors
/// `INVALID_INPUT` naming the member for a value outside its domain, an
/// unknown preset, or a custom set without its three dielectric numbers.
#[allow(
    clippy::too_many_lines,
    reason = "one paragraph per member of the block, in its order"
)]
pub(super) fn model(block: &PlaneWaveSolvationSpec) -> Result<(Model, PlaneWaveSolvationSpec)> {
    let field = |member: &str| format!("{FIELD}.{member}");
    let preset = block.preset.as_deref().unwrap_or(PRESETS[0].0);
    let base = if preset == CUSTOM {
        let required = [
            ("permittivity", block.permittivity),
            ("rho_min", block.rho_min),
            ("rho_max", block.rho_max),
        ];
        if let Some((member, _)) = required.iter().find(|(_, v)| v.is_none()) {
            return Err(invalid(
                &field(member),
                "a custom continuum has no base values: give permittivity, rho_min and rho_max (the surface tension and pressure default to zero), or name a preset",
            ));
        }
        [0.0, 0.0, 0.0, 0.0, 0.0]
    } else {
        PRESETS
            .iter()
            .find(|(name, _)| *name == preset)
            .map(|(_, values)| *values)
            .ok_or_else(|| {
                invalid(
                    &field("preset"),
                    "expected \"water\", \"water_cation\", \"water_anion\", \"electrostatic\" or \"custom\"",
                )
            })?
    };
    let permittivity = block.permittivity.unwrap_or(base[0]);
    let rho_min = block.rho_min.unwrap_or(base[1]);
    let rho_max = block.rho_max.unwrap_or(base[2]);
    let tension = block.surface_tension_dyn_cm.unwrap_or(base[3]);
    let pressure = block.pressure_gpa.unwrap_or(base[4]);
    if !(finite(permittivity) && permittivity >= 1.0) {
        return Err(invalid(
            &field("permittivity"),
            "the bulk permittivity must be finite and at least 1",
        ));
    }
    if !(finite(rho_min) && finite(rho_max) && rho_min > 0.0 && rho_min < rho_max) {
        return Err(invalid(
            &field("rho_min"),
            "need 0 < rho_min < rho_max, both finite, in electrons/Bohr^3",
        ));
    }
    if !(finite(tension) && finite(pressure)) {
        return Err(invalid(
            &field("surface_tension_dyn_cm"),
            "the surface tension (dyn/cm) and pressure (GPa) must be finite",
        ));
    }
    let mut model = Model {
        permittivity,
        rho_min,
        rho_max,
        surface_tension: tension * HARTREE_PER_BOHR2_PER_DYN_CM,
        pressure: pressure * HARTREE_PER_BOHR3_PER_GPA,
        ..Model::water()
    };
    if let Some(spread) = block.ion_spread_bohr {
        if !(finite(spread) && spread > 0.0) {
            return Err(invalid(
                &field("ion_spread_bohr"),
                "the Gaussian ionic width must be positive and finite, in Bohr",
            ));
        }
        model.ion_spread = spread;
    }
    if let Some(tolerance) = block.tolerance_ha {
        if !(finite(tolerance) && tolerance > 0.0) {
            return Err(invalid(
                &field("tolerance_ha"),
                "the Poisson tolerance must be positive and finite, in Hartree",
            ));
        }
        model.tolerance = tolerance;
    }
    if let Some(width) = block.smoothing_bohr {
        if !(finite(width) && width >= 0.0) {
            return Err(invalid(
                &field("smoothing_bohr"),
                "the cavity smoothing width must be finite and nonnegative, in Bohr",
            ));
        }
        model.smoothing = width;
    }
    if let Some(floor) = block.surface_floor {
        if !(finite(floor) && floor >= 0.0) {
            return Err(invalid(
                &field("surface_floor"),
                "the surface floor must be finite and nonnegative, in electrons/Bohr^4",
            ));
        }
        model.surface_floor = floor;
    }
    if let Some(given) = block.asymmetry {
        let candle = Asymmetry::candle_water();
        let asymmetry = Asymmetry {
            sensitivity: given.sensitivity.unwrap_or(candle.sensitivity),
            limit: given.limit.unwrap_or(candle.limit),
            width: given.width_bohr.unwrap_or(candle.width),
        };
        if !(finite(asymmetry.sensitivity)
            && finite(asymmetry.limit)
            && asymmetry.limit >= 0.0
            && finite(asymmetry.width)
            && asymmetry.width > 0.0)
        {
            return Err(invalid(
                &field("asymmetry"),
                "need a finite sensitivity, a finite nonnegative limit and a positive width in Bohr",
            ));
        }
        model.asymmetry = Some(asymmetry);
    }
    let boundary = block
        .boundary
        .unwrap_or(PlaneWaveSolvationBoundary::Periodic);
    model.boundary = match boundary {
        PlaneWaveSolvationBoundary::Periodic => Boundary::Periodic,
        PlaneWaveSolvationBoundary::Isolated => Boundary::Isolated,
    };
    let start = block.start.as_deref().unwrap_or(STARTS[0]);
    model.start = match (start, block.start_residual) {
        ("immediate", None) => Start::Immediate,
        ("immediate", Some(_)) => {
            return Err(invalid(
                &field("start_residual"),
                "a residual is read by start = \"delayed\" only; remove it",
            ));
        }
        ("delayed", Some(residual)) if finite(residual) && residual > 0.0 => {
            Start::Delayed { residual }
        }
        ("delayed", _) => {
            return Err(invalid(
                &field("start_residual"),
                "start = \"delayed\" needs the density residual that switches the continuum on, positive, in electrons",
            ));
        }
        _ => {
            return Err(invalid(
                &field("start"),
                "expected \"immediate\" or \"delayed\"",
            ));
        }
    };
    let electrolyte = block
        .electrolyte
        .as_ref()
        .map(|given| electrolyte(given, &model))
        .transpose()?;
    model.electrolyte = electrolyte.as_ref().map(|(e, _)| *e);
    // The engine's own domain check, with its field names, last: it also
    // covers the combinations of members (the surface width against
    // rho_min, the bulk ions' room in a size-modified electrolyte).
    model.check()?;
    let canonical = PlaneWaveSolvationSpec {
        preset: Some(preset.to_owned()),
        permittivity: Some(permittivity),
        rho_min: Some(rho_min),
        rho_max: Some(rho_max),
        surface_tension_dyn_cm: Some(tension),
        pressure_gpa: Some(pressure),
        ion_spread_bohr: Some(model.ion_spread),
        tolerance_ha: Some(model.tolerance),
        smoothing_bohr: Some(model.smoothing),
        surface_floor: Some(model.surface_floor),
        asymmetry: model.asymmetry.map(|a| PlaneWaveSolvationAsymmetrySpec {
            sensitivity: Some(a.sensitivity),
            limit: Some(a.limit),
            width_bohr: Some(a.width),
        }),
        boundary: Some(boundary),
        start: Some(start.to_owned()),
        start_residual: match model.start {
            Start::Immediate => None,
            Start::Delayed { residual } => Some(residual),
        },
        electrolyte: electrolyte.map(|(_, written)| written),
        vacuum_reference: Some(block.vacuum_reference.unwrap_or(false)),
    };
    Ok((model, canonical))
}

/// The electrolyte `given` describes, against the dielectric of `model`.
fn electrolyte(
    given: &PlaneWaveElectrolyteSpec,
    model: &Model,
) -> Result<(Electrolyte, PlaneWaveElectrolyteSpec)> {
    let field = |member: &str| format!("{FIELD}.electrolyte.{member}");
    let mut e = Electrolyte::monovalent(given.concentration_molar);
    if !(finite(e.concentration) && e.concentration > 0.0) {
        return Err(invalid(
            &field("concentration_molar"),
            "the concentration must be positive and finite, in mol/L",
        ));
    }
    if let Some(valence) = given.valence {
        if !(finite(valence) && valence > 0.0) {
            return Err(invalid(
                &field("valence"),
                "the ions' valence must be positive and finite",
            ));
        }
        e.valence = valence;
    }
    if let Some(temperature) = given.temperature_k {
        if !(finite(temperature) && temperature > 0.0) {
            return Err(invalid(
                &field("temperature_k"),
                "the temperature must be positive and finite, in K",
            ));
        }
        e.temperature = temperature;
    }
    let response = given.response.as_deref().unwrap_or(RESPONSES[0]);
    e.response = match (response, given.ion_radius_bohr) {
        ("linear", None) => Response::Linear,
        ("nonlinear", None) => Response::Nonlinear,
        ("linear" | "nonlinear", Some(_)) => {
            return Err(invalid(
                &field("ion_radius_bohr"),
                "an ion radius is read by response = \"size_modified\" only; remove it",
            ));
        }
        ("size_modified", Some(radius)) if finite(radius) && radius > 0.0 => {
            Response::ions_of_radius(radius)
        }
        ("size_modified", _) => {
            return Err(invalid(
                &field("ion_radius_bohr"),
                "a size-modified electrolyte needs the ion radius, positive and finite, in Bohr",
            ));
        }
        _ => {
            return Err(invalid(
                &field("response"),
                "expected \"linear\", \"nonlinear\" or \"size_modified\"",
            ));
        }
    };
    // The ions' switch defaults to the dielectric's, and the engine reads
    // `None` as exactly those two numbers, so they are written back.
    let exclusion = given.exclusion.unwrap_or([model.rho_min, model.rho_max]);
    if !(finite(exclusion[0]) && finite(exclusion[1]) && exclusion[0] > 0.0)
        || exclusion[0] >= exclusion[1]
    {
        return Err(invalid(
            &field("exclusion"),
            "need [rho_min, rho_max] with 0 < rho_min < rho_max, in electrons/Bohr^3",
        ));
    }
    e.exclusion = given.exclusion.map(|[low, high]| (low, high));
    if let Some(width) = given.smoothing_bohr {
        if !(finite(width) && width >= 0.0) {
            return Err(invalid(
                &field("smoothing_bohr"),
                "the ion cavity's smoothing width must be finite and nonnegative, in Bohr",
            ));
        }
        e.smoothing = width;
    }
    let written = PlaneWaveElectrolyteSpec {
        concentration_molar: e.concentration,
        valence: Some(e.valence),
        temperature_k: Some(e.temperature),
        response: Some(response.to_owned()),
        ion_radius_bohr: given.ion_radius_bohr,
        exclusion: Some(exclusion),
        smoothing_bohr: Some(e.smoothing),
    };
    Ok((e, written))
}

/// The grand-canonical target `block` describes and its canonical spelling.
///
/// # Errors
/// `INVALID_INPUT` naming the member for a value outside its domain or an
/// unknown electrode reference.
pub(super) fn target(
    block: &PlaneWaveFixedPotentialSpec,
) -> Result<(Target, PlaneWaveFixedPotentialSpec)> {
    let field = |member: &str| format!("{FIXED_FIELD}.{member}");
    if !finite(block.electron_potential_ev) {
        return Err(invalid(
            &field("electron_potential_ev"),
            "the target electron potential must be finite, in eV",
        ));
    }
    let mut target = Target::new(block.electron_potential_ev * HARTREE_PER_EV);
    let positive = |value: f64| finite(value) && value > 0.0;
    if let Some(tolerance) = block.tolerance_ev {
        if !positive(tolerance) {
            return Err(invalid(
                &field("tolerance_ev"),
                "the tolerance must be positive and finite, in eV",
            ));
        }
        target.tolerance = tolerance * HARTREE_PER_EV;
    }
    if let Some(cycles) = block.max_cycles {
        if cycles == 0 {
            return Err(invalid(
                &field("max_cycles"),
                "at least one ground state is needed",
            ));
        }
        target.max_cycles = cycles;
    }
    if let Some(capacitance) = block.capacitance_e_per_ev {
        if !positive(capacitance) {
            return Err(invalid(
                &field("capacitance_e_per_ev"),
                "the capacitance guess must be positive and finite, in electrons per eV",
            ));
        }
        target.capacitance = capacitance / HARTREE_PER_EV;
    }
    if let Some(step) = block.max_step_e {
        if !positive(step) {
            return Err(invalid(
                &field("max_step_e"),
                "the largest charge step must be positive and finite, in electrons",
            ));
        }
        target.max_step = step;
    }
    if let Some(name) = block.electrode_reference.as_deref()
        && !references::ELECTRODE_NAMES.contains(&name)
    {
        return Err(invalid(
            &field("electrode_reference"),
            &format!(
                "no electrode reference is named {name:?}; the named references are {}",
                references::ELECTRODE_NAMES.join(", ")
            ),
        ));
    }
    let canonical = PlaneWaveFixedPotentialSpec {
        electron_potential_ev: block.electron_potential_ev,
        tolerance_ev: Some(block.tolerance_ev.unwrap_or(1e-3)),
        max_cycles: Some(target.max_cycles),
        capacitance_e_per_ev: Some(block.capacitance_e_per_ev.unwrap_or(1.0)),
        max_step_e: Some(target.max_step),
        electrode_reference: block.electrode_reference.clone(),
    };
    Ok((target, canonical))
}

/// Resolve both blocks of `block` into `settings` and the canonical block.
///
/// # Errors
/// As [`model`] and [`target`].
pub(super) fn resolve(
    block: &PlaneWaveSpec,
    canonical: &mut PlaneWaveSpec,
    settings: &mut Settings,
) -> Result<()> {
    if let Some(given) = block.solvation.as_ref() {
        let (model, written) = model(given)?;
        settings.solvation = Some(model);
        canonical.solvation = Some(written);
    }
    if let Some(given) = block.fixed_potential.as_ref() {
        let (_, written) = target(given)?;
        canonical.fixed_potential = Some(written);
    }
    Ok(())
}

/// Refuse every combination the continuum or the loop is not derived or
/// wired for, from the canonical document alone.
///
/// # Errors
/// `UNSUPPORTED` or `INVALID_INPUT`, naming the members.
#[allow(
    clippy::too_many_lines,
    reason = "one refusal per combination, the continuum's then the loop's"
)]
pub(super) fn refuse(
    cell: &CellSpec,
    block: &PlaneWaveSpec,
    settings: &Settings,
    prop: &str,
    contract: bool,
) -> Result<()> {
    let Some(model) = settings.solvation.as_ref() else {
        if block.fixed_potential.is_some() {
            return Err(unsupported(
                &format!("{FIXED_FIELD} without {FIELD}"),
                "the electrode potential is measured from the bulk electrolyte of a continuum solvent; add cell.plane_wave.solvation with an electrolyte",
            ));
        }
        return Ok(());
    };
    let slab = cell.periodic != [true; 3];
    if slab && settings.dipole_correction {
        return Err(unsupported(
            &format!(
                "{FIELD} on a slab with the dipole correction (cell.plane_wave.dipole_correction, true by default on a slab){}",
                if model.electrolyte.is_some() {
                    " and an electrolyte"
                } else {
                    ""
                }
            ),
            "the sawtooth corrects the vacuum Poisson equation, not the dielectric or an ionic countercharge; set cell.plane_wave.dipole_correction = false (an electrolyte screens the slab's field, a dielectric alone screens the image field by the bulk permittivity)",
        ));
    }
    if model.boundary == Boundary::Isolated {
        if model.electrolyte.is_some() {
            return Err(unsupported(
                &format!("{FIELD}.boundary = \"isolated\" with an electrolyte"),
                "the electrolyte neutralises the cell and screens the images itself; use the periodic boundary",
            ));
        }
        if slab {
            return Err(unsupported(
                &format!("{FIELD}.boundary = \"isolated\" on a slab"),
                "the point-countercharge expansion is derived for a molecule in a cubic box",
            ));
        }
    }
    if cell.spin.as_deref() == Some(super::spinor::NONCOLLINEAR) || cell.spin_orbit == Some(true) {
        return Err(unsupported(
            &format!("{FIELD} with a non-collinear ground state (cell.spin, cell.spin_orbit)"),
            "the continuum is wired into the collinear cycle only; use cell.plane_wave.spin for a collinear spin-polarised run",
        ));
    }
    if contract {
        return Err(unsupported(
            &format!("{FIELD} with the accuracy contract (task.target)"),
            "the contract's ladder and its calibration are for cells in vacuum; pin the cutoff and the mesh",
        ));
    }
    if !PROPERTIES.contains(&prop) {
        return Err(unsupported(
            &format!("{FIELD} with task.prop = {prop:?}"),
            &format!(
                "a solvated plane-wave job computes task.prop in {}: phonons, dielectric response, downfolding, GW and defect embedding would need the linear response of the generalised Poisson equation or have not been validated in a continuum (density-functional perturbation theory in a continuum is refused by the engine)",
                PROPERTIES.join(", ")
            ),
        ));
    }
    let cell_free = cell.relax.as_ref().and_then(|r| r.strain_mask) != Some([true; 6]);
    if prop == "optimize" && model.asymmetry.is_some() && cell_free {
        return Err(unsupported(
            &format!("{FIELD}.asymmetry with task.prop = \"optimize\" and a cell free to move"),
            "the stress of a charge-asymmetric cavity is not derived; relax the atoms in a held cell (cell.relax.strain_mask = [true, true, true, true, true, true]) or use the symmetric cavity",
        ));
    }
    let reference = block
        .solvation
        .as_ref()
        .and_then(|s| s.vacuum_reference)
        .unwrap_or(false);
    if reference && !REFERENCE_PROPERTIES.contains(&prop) {
        return Err(unsupported(
            &format!("{FIELD}.vacuum_reference with task.prop = {prop:?}"),
            "the vacuum reference is converged at the job's one structure, for task.prop = \"energy\" or \"gradient\"; a relaxed or path quantity would difference structures that are not the same",
        ));
    }
    if block.fixed_potential.is_some() {
        if model.electrolyte.is_none() {
            return Err(unsupported(
                &format!("{FIXED_FIELD} without an electrolyte ({FIELD}.electrolyte)"),
                "the electrolyte supplies both the countercharge of the charged cell and the bulk potential the Fermi level is measured from; add one to the solvation block",
            ));
        }
        let smeared = block
            .occupations
            .is_some_and(|o| o.kind != PlaneWaveSmearing::Fixed);
        if !smeared {
            return Err(unsupported(
                &format!("{FIXED_FIELD} with fixed occupations"),
                "the electron count must vary continuously with the Fermi level; set cell.plane_wave.occupations to a smearing",
            ));
        }
        if !matches!(settings.spin, Spin::Unpolarised) {
            return Err(unsupported(
                &format!("{FIXED_FIELD} on a spin-polarised run"),
                "one Fermi level is steered; run unpolarised",
            ));
        }
        if !FIXED_PROPERTIES.contains(&prop) {
            return Err(unsupported(
                &format!("{FIXED_FIELD} with task.prop = {prop:?}"),
                "the loop converges one structure at a fixed potential, for task.prop = \"energy\" or \"gradient\"; a relaxation at fixed potential would need the loop at every step",
            ));
        }
        if reference {
            return Err(unsupported(
                &format!("{FIELD}.vacuum_reference with {FIXED_FIELD}"),
                "the grand-canonical state is charged by the loop, and no vacuum state has that charge and that potential; drop one",
            ));
        }
    }
    Ok(())
}

/// The side of a cubic cell with axes along x, y, z, or `None`: the test
/// `qemicore_pw::solvation` makes for the isolated boundary, on the
/// structure's own lattice vectors.
fn cubic_side(vectors: [[f64; 3]; 3]) -> Option<f64> {
    let side = vectors[0][0];
    let tolerance = 1e-9 * side.abs();
    let cubic = (0..3).all(|i| {
        (0..3).all(|a| {
            let expected = if i == a { side } else { 0.0 };
            (vectors[i][a] - expected).abs() <= tolerance
        })
    });
    (cubic && side > 0.0).then_some(side)
}

/// What the structure decides: the isolated boundary needs a cubic cell.
///
/// # Errors
/// `UNSUPPORTED` naming the boundary for a non-cubic cell.
pub(super) fn admit(crystal: &Crystal, resolved: &Resolved) -> Result<()> {
    let isolated = resolved
        .settings
        .solvation
        .is_some_and(|m| m.boundary == Boundary::Isolated);
    if isolated && cubic_side(crystal.lattice().vectors_bohr()).is_none() {
        return Err(unsupported(
            &format!("{FIELD}.boundary = \"isolated\" outside a cubic cell"),
            "the point-countercharge expansion is derived for a molecule in a cubic box with axes along x, y and z",
        ));
    }
    Ok(())
}

/// Whether the job asks for the grand-canonical loop.
pub(super) fn fixed_requested(resolved: &Resolved) -> bool {
    resolved.block().fixed_potential.is_some()
}

/// The grand-canonical loop of `resolved`, from its canonical block.
///
/// # Errors
/// As [`target`] and [`fixed_potential::run`].
pub(super) fn run_fixed(
    ctx: &Ctx,
    crystal: &Crystal,
    resolved: &Resolved,
) -> Result<(GrandCanonical, PlaneWaveFixedPotential)> {
    let block = resolved
        .block()
        .fixed_potential
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "plane_wave::solvation".into(),
            message: "the fixed-potential loop was reached without its block".into(),
        })?;
    let (target, written) = target(block)?;
    let grand = fixed_potential::run(
        ctx,
        crystal,
        resolved.functional.as_ref(),
        &resolved.settings,
        &target,
    )?;
    let record = fixed_record(&grand, &target, &written)?;
    Ok((grand, record))
}

/// The result block of a grand-canonical loop.
fn fixed_record(
    grand: &GrandCanonical,
    target: &Target,
    written: &PlaneWaveFixedPotentialSpec,
) -> Result<PlaneWaveFixedPotential> {
    let ev = |hartree: f64| hartree / HARTREE_PER_EV;
    let cycles: Vec<PlaneWaveFixedPotentialCycle> = grand
        .cycles
        .iter()
        .map(|c| PlaneWaveFixedPotentialCycle {
            charge: c.charge,
            fermi_level_ha: c.fermi_level,
            solvent_potential_ha: c.solvent_potential,
            electron_potential_ev: ev(c.electron_potential),
            free_energy: c.free_energy,
            grand_potential: c.grand_potential,
        })
        .collect();
    let last = grand.cycles.last().ok_or_else(|| QError::Internal {
        location: "plane_wave::solvation".into(),
        message: "the fixed-potential loop returned no ground state".into(),
    })?;
    let electron_potential_ev = ev(last.electron_potential);
    let electrode_potential_v = -electron_potential_ev;
    let against_reference = written
        .electrode_reference
        .as_deref()
        .map(|name| -> Result<PlaneWaveElectrodeReference> {
            let reference = references::electrode(name)?;
            Ok(PlaneWaveElectrodeReference {
                name: reference.name.to_owned(),
                label: reference.label.to_owned(),
                absolute_potential_v: reference.absolute_potential,
                electrode_potential_v: electrode_potential_v - reference.absolute_potential,
                range_v: [reference.term.minus, reference.term.plus],
            })
        })
        .transpose()?;
    Ok(PlaneWaveFixedPotential {
        target_ev: ev(target.electron_potential),
        tolerance_ev: ev(target.tolerance),
        converged: grand.converged,
        cycles,
        charge: last.charge,
        electrons: grand.ground.electrons,
        electron_potential_ev,
        electrode_potential_v,
        reference: REFERENCE_STATEMENT.into(),
        against_reference,
    })
}

/// The error of a loop that stopped off target, reported after its block.
pub(super) fn fixed_failure(record: &PlaneWaveFixedPotential) -> Option<QError> {
    if record.converged {
        return None;
    }
    let missed = (record.electron_potential_ev - record.target_ev).abs();
    Some(QError::ScfNoConvergence {
        iterations: u32::try_from(record.cycles.len()).unwrap_or(u32::MAX),
        residual: missed,
        threshold: record.tolerance_ev,
        stage: "plane_wave/fixed_potential (electron potential off target, eV)".into(),
    })
}

/// The solvation block of a converged solvated ground state: the engine's
/// re-evaluated decomposition and, with the vacuum reference, the same cell
/// converged in vacuum and the solvation free energy of the reported member.
///
/// # Errors
/// As [`solvation::run`] and [`scf::run`]; `SCF_NO_CONVERGENCE` for a
/// vacuum reference that did not converge.
pub(super) fn block(
    ctx: &Ctx,
    crystal: &Crystal,
    ground: &Ground,
    resolved: &Resolved,
    reported: f64,
) -> Result<PlaneWaveSolvation> {
    let report = solvation::run(ctx, ground)?;
    let given = resolved
        .block()
        .solvation
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "plane_wave::solvation".into(),
            message: "a solvated ground state was reported without its block".into(),
        })?;
    let isolated = report.isolated.map(|i| PlaneWaveSolvationIsolated {
        correction: i.correction,
        monopole: i.monopole,
        lost_charge: i.lost_charge,
    });
    let vacuum = if given.vacuum_reference == Some(true) {
        let settings = Settings {
            solvation: None,
            ..resolved.settings
        };
        let vacuum = scf::run(
            &ctx.child("vacuum-reference"),
            crystal,
            resolved.functional.as_ref(),
            &settings,
        )?;
        if !vacuum.converged {
            return Err(super::not_converged(
                &vacuum,
                "plane_wave/solvation/vacuum_reference",
            ));
        }
        let energy =
            if ground.settings().occupations == qemicore_pw::occupations::Occupations::Fixed {
                vacuum.energies.total
            } else {
                vacuum.energies.free
            };
        Some(PlaneWaveSolvationVacuum {
            energy,
            iterations: u32::try_from(vacuum.history.len()).unwrap_or(u32::MAX),
            energy_solvated: reported,
            free_energy_solvation: reported - energy + isolated.map_or(0.0, |i| i.correction),
        })
    } else {
        None
    };
    let model = resolved.settings.solvation.unwrap_or_else(Model::water);
    Ok(PlaneWaveSolvation {
        preset: given.preset.clone().unwrap_or_default(),
        permittivity: model.permittivity,
        electrostatic: report.electrostatic,
        cavitation: report.cavitation,
        pressure_volume: report.pressure_volume,
        total: report.total,
        surface_bohr2: report.surface,
        volume_bohr3: report.volume,
        poisson_error: report.poisson_error,
        poisson_error_rigorous: report.rigorous,
        iterations: report.iterations,
        electrolyte_charge: report.electrolyte_charge,
        solvent_potential_ha: report.solvent_potential,
        ion_overlap: report.ion_overlap,
        isolated,
        vacuum,
    })
}

/// The Poisson certificate's term in a solvated job's budget: one-sided,
/// the true electrostatic energy above the reported one by at most it.
pub(super) fn poisson_term(block: &PlaneWaveSolvation) -> ErrorTerm {
    ErrorTerm {
        source: Some(POISSON_TERM_SOURCE.into()),
        ..ErrorTerm::asymmetric(
            TermKind::Numeric,
            0.0,
            block.poisson_error,
            if block.poisson_error_rigorous {
                ConfidenceBasis::Bound
            } else {
                ConfidenceBasis::Heuristic
            },
        )
    }
}

/// The capabilities document's entry for both blocks.
pub(super) fn capabilities() -> Value {
    json!({
        "solvation": {
            "field": FIELD,
            "model": "SCCS (Andreussi, Dabo and Marzari 2012) in the plane-wave cycle: energies, forces and stress carry E_el + (alpha + gamma) S + beta V",
            "presets": PRESETS.iter().map(|(name, v)| json!({"name": name, "permittivity": v[0], "rho_min": v[1], "rho_max": v[2], "surface_tension_dyn_cm": v[3], "pressure_gpa": v[4]})).collect::<Vec<_>>(),
            "custom": "preset = \"custom\" needs permittivity, rho_min and rho_max; surface tension and pressure default to 0",
            "members": ["preset", "permittivity", "rho_min", "rho_max", "surface_tension_dyn_cm", "pressure_gpa", "ion_spread_bohr (0.5)", "tolerance_ha (1e-10)", "smoothing_bohr (0)", "surface_floor (0)", "asymmetry {sensitivity (36.5), limit (3), width_bohr (0.994)}", "boundary (periodic | isolated)", "start (immediate | delayed, with start_residual)", "electrolyte {concentration_molar, valence (1), temperature_k (298.15), response (linear | nonlinear | size_modified, with ion_radius_bohr), exclusion ([rho_min, rho_max] of the dielectric), smoothing_bohr (0)}", "vacuum_reference (false)"],
            "properties": PROPERTIES,
            "reported": "plane_wave.solvation (decomposition, surface, volume, poisson_error, iterations, electrolyte charge, solvent potential, ion overlap, isolated correction, vacuum reference); energies/forces/stress .solvation",
            "budget": {"term": POISSON_TERM_SOURCE, "omitted": MODEL_FORM_OMISSION},
            "refused": ["dipole_correction on a slab", "isolated boundary with an electrolyte, on a slab or outside a cubic cell", "non-collinear spin", "phonons, dielectric, downfold, gw, qdet", "task.target", "optimize with a free cell and an asymmetric cavity", "vacuum_reference beyond energy and gradient"],
            "written_back": "fully resolved when present"
        },
        "fixed_potential": {
            "field": FIXED_FIELD,
            "members": ["electron_potential_ev", "tolerance_ev (0.001)", "max_cycles (12)", "capacitance_e_per_ev (1)", "max_step_e (0.5)", "electrode_reference (she-kelly2006)"],
            "needs": "cell.plane_wave.solvation with an electrolyte, a smearing, an unpolarised run",
            "properties": FIXED_PROPERTIES,
            "reference": REFERENCE_STATEMENT
        }
    })
}
