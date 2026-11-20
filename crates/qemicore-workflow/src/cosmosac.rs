//! COSMO-SAC on a job's conductor surface (`method.continuum.conductor.cosmosac`).
//!
//! A conductor-limit job ([`crate::environment`]) converges one more field
//! in the conductor and reports its screening charges. COSMO-SAC
//! ([`qemicore_solv::cosmosac`]) turns those charges, and those of every
//! other component of a liquid, into activity coefficients. This module is
//! the post-step that does that from a job:
//!
//! - **The solute** is the job's molecule, on the surface the job already
//!   converged. Neutral only: COSMO-SAC has no ion parameters, so a charged
//!   solute is refused by name.
//! - **Every other component** (the mixture's, and water and 1-octanol for
//!   `log_p`) is a neutral closed-shell molecule whose conductor surface is
//!   converged here **at the job's own level**: its basis, functional, SCF
//!   settings, cavity and outlying-charge policy. A component is either given
//!   (`geom`) or named from the vendored PubChem conformers of
//!   `data/solvation/cosmosac/logp-set.xyz`, the structures the `log P`
//!   benchmark was measured on. Surfaces are memoised within a process by
//!   their level, so a batch of solutes at one level converges water and
//!   octanol once; a fresh process converges them again.
//! - **The constants** are the published ones (fitted to DMol3 VWN-BP/DNP
//!   surfaces) or the opt-in RHF/6-31G refit. Either way they are applied at
//!   a level they were not fitted at, so every number carries the
//!   level-transfer spread of [`qemicore_solv::cosmosac::run`] and the result
//!   carries a `COSMOSAC_LEVEL_TRANSFER` warning saying so. The `log P`
//!   block also carries the held-out benchmark RMSE of the constants and
//!   whether this job ran at the level it was measured at.
//! - **A solvation free energy** from the gas is outside COSMO-SAC: it needs
//!   the pure solute's vapour pressure, which the job must supply as
//!   experimental input.
//!
//! The block changes no energy and adds no budget term: activity
//! coefficients are not the job's energy.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::job::{
    CosmoSacComponentSpec, CosmoSacMixtureSpec, CosmoSacSpec, JobSpec,
};
use qemicore_common::schema::result::{
    CosmoSacComponentInfo, CosmoSacInfo, CosmoSacLogPInfo, CosmoSacMixtureInfo,
    CosmoSacSolvationInfo,
};
use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_common::{QError, Result};
use qemicore_dft::contribution::XcContribution;
use qemicore_ints::MdEngine;
use qemicore_mol::{Molecule, io};
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::conductor::{self, ConductorSurface};
use qemicore_solv::cosmosac::{
    self, Component, Parameters, ProfileSettings, UncertaintyModel, Variant, partition,
};
use qemicore_solv::cpcm;
use qemicore_solv::outlying::OutlyingCorrection;

/// The field the block is read from, for refusals.
const FIELD: &str = "method.continuum.conductor.cosmosac";

/// The model spellings `variant` takes.
pub const VARIANTS: [&str; 2] = ["sac2010", "sac2002"];

/// The constant sets `parameters` takes.
pub const PARAMETER_SETS: [&str; 2] = ["published", "refit_rhf_631g"];

/// The default temperature, K.
pub const DEFAULT_TEMPERATURE: f64 = 298.15;

/// The warning every COSMO-SAC result carries.
pub const LEVEL_TRANSFER_WARNING: &str = "COSMOSAC_LEVEL_TRANSFER";

/// The level and cavity the `log P` benchmark RMSE was measured at
/// ([`qemicore_solv::cosmosac::LOGP_BENCHMARK_RMSE`]).
pub const BENCHMARK_LEVEL: &str = "RHF/6-31G conductor surfaces on the default cavity \
    (1.2 x Bondi, default frequency) of the vendored PubChem conformers; 8 held-out H/C/O \
    neutrals";

/// The vendored conformers: water, 1-octanol and the 16 other molecules of
/// the `log P` set (`data/solvation/cosmosac/README.md`).
const VENDORED: &str = include_str!("../../../data/solvation/cosmosac/logp-set.xyz");

/// How many component surfaces a process keeps.
const CACHE_CAPACITY: usize = 64;

/// Component surfaces converged in this process, by component and level.
static SURFACES: LazyLock<Mutex<HashMap<String, ConductorSurface>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Where a component's structure came from.
#[derive(Debug, Clone)]
enum Structure {
    /// A vendored conformer, by name.
    Vendored,
    /// Given in the job, with its format.
    Given {
        geom: String,
        format: Option<String>,
    },
}

/// One component besides the solute.
#[derive(Debug, Clone)]
struct ComponentRequest {
    name: String,
    structure: Structure,
    molecule: Molecule,
    /// The text its surface is memoised by.
    geometry: String,
}

/// A resolved COSMO-SAC block.
#[derive(Debug, Clone)]
pub(crate) struct Resolved {
    variant: Variant,
    refit: bool,
    parameters: Parameters,
    temperature: f64,
    uncertainty: UncertaintyModel,
    profile: ProfileSettings,
    log_p: bool,
    mixture: Option<(Vec<ComponentRequest>, Vec<f64>)>,
    vapour_pressure: Option<f64>,
    solvent_molar_volume: Option<f64>,
}

fn invalid(member: &str, message: String) -> QError {
    QError::InvalidInput {
        field: if member.is_empty() {
            FIELD.to_owned()
        } else {
            format!("{FIELD}.{member}")
        },
        message,
    }
}

fn spelled<T: Copy>(member: &str, given: &str, table: &[(&str, T)]) -> Result<T> {
    let wanted = given.trim().to_ascii_lowercase().replace('-', "_");
    table
        .iter()
        .find(|(name, _)| *name == wanted)
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            invalid(
                member,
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

/// The vendored conformer `name` (case-insensitive) as an XYZ frame.
fn vendored(name: &str) -> Option<String> {
    let lines: Vec<&str> = VENDORED.lines().collect();
    let mut k = 0;
    while k < lines.len() {
        let n: usize = lines[k].trim().parse().ok()?;
        let frame = lines.get(k..k + 2 + n)?;
        let tagged = frame[1]
            .split_whitespace()
            .find_map(|f| f.strip_prefix("name="))?;
        if tagged.eq_ignore_ascii_case(name.trim()) {
            return Some(frame.join("\n"));
        }
        k += 2 + n;
    }
    None
}

/// The names of the vendored conformers.
fn vendored_names() -> Vec<&'static str> {
    VENDORED
        .lines()
        .filter_map(|l| l.split_whitespace().find_map(|f| f.strip_prefix("name=")))
        .collect()
}

/// A neutral closed-shell molecule from its text.
fn neutral(member: &str, text: &str, format: Option<&str>) -> Result<Molecule> {
    let format = match format {
        Some(name) => io::Format::from_name(name),
        None => io::Format::classify(text),
    }
    .map_err(|error| invalid(member, error.to_string()))?;
    let mol = io::parse(text, format, 0, 1).map_err(|error| invalid(member, error.to_string()))?;
    let electrons: u32 = mol.atoms.iter().map(|a| a.z).sum();
    if !electrons.is_multiple_of(2) {
        return Err(invalid(
            member,
            format!(
                "a COSMO-SAC component is a neutral closed-shell molecule; this one has \
                 {electrons} electrons"
            ),
        ));
    }
    Ok(mol)
}

fn component_request(index: usize, given: &CosmoSacComponentSpec) -> Result<ComponentRequest> {
    let member = format!("mixture.components[{index}]");
    let name = given.name.trim();
    if name.is_empty() || name.eq_ignore_ascii_case("solute") {
        return Err(invalid(
            &format!("{member}.name"),
            format!(
                "a component needs a name other than \"solute\" (the job's molecule); got \
                 {:?}",
                given.name
            ),
        ));
    }
    if let Some(geom) = given.geom.as_deref() {
        let molecule = neutral(&format!("{member}.geom"), geom, given.format.as_deref())?;
        return Ok(ComponentRequest {
            name: name.to_owned(),
            structure: Structure::Given {
                geom: geom.to_owned(),
                format: given.format.clone(),
            },
            molecule,
            geometry: geom.to_owned(),
        });
    }
    if given.format.is_some() {
        return Err(invalid(
            &format!("{member}.format"),
            "a format is read with geom only".into(),
        ));
    }
    let frame = vendored(name).ok_or_else(|| {
        invalid(
            &format!("{member}.geom"),
            format!(
                "no structure given and {name:?} is not a vendored conformer; give geom, or \
                 name one of {}",
                vendored_names().join(", ")
            ),
        )
    })?;
    let molecule = neutral(&format!("{member}.name"), &frame, Some("xyz"))?;
    Ok(ComponentRequest {
        name: name.to_ascii_lowercase(),
        structure: Structure::Vendored,
        molecule,
        geometry: frame,
    })
}

fn vendored_request(name: &str) -> Result<ComponentRequest> {
    let frame = vendored(name).ok_or_else(|| QError::Internal {
        location: "cosmosac::vendored".into(),
        message: format!("the vendored set lost {name:?}"),
    })?;
    Ok(ComponentRequest {
        name: name.to_owned(),
        structure: Structure::Vendored,
        molecule: neutral("log_p", &frame, Some("xyz"))?,
        geometry: frame,
    })
}

fn positive(member: &str, value: f64, unit: &str) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(
            member,
            format!("must be positive and finite{unit}; got {value}"),
        ))
    }
}

fn mixture(given: &CosmoSacMixtureSpec) -> Result<(Vec<ComponentRequest>, Vec<f64>)> {
    if given.components.is_empty() {
        return Err(invalid(
            "mixture.components",
            "a mixture needs at least one component besides the solute".into(),
        ));
    }
    let components = given
        .components
        .iter()
        .enumerate()
        .map(|(index, c)| component_request(index, c))
        .collect::<Result<Vec<_>>>()?;
    for (i, a) in components.iter().enumerate() {
        if components[..i].iter().any(|b| b.name == a.name) {
            return Err(invalid(
                "mixture.components",
                format!("the component name {:?} is given twice", a.name),
            ));
        }
    }
    if given.x.len() != components.len() + 1 {
        return Err(invalid(
            "mixture.x",
            format!(
                "one mole fraction for the solute and one per component: {} needed, {} given",
                components.len() + 1,
                given.x.len()
            ),
        ));
    }
    if given.x.iter().any(|v| !(v.is_finite() && *v >= 0.0))
        || (given.x.iter().sum::<f64>() - 1.0).abs() > 1e-9
    {
        return Err(invalid(
            "mixture.x",
            format!(
                "mole fractions are non-negative and sum to one; got {:?}",
                given.x
            ),
        ));
    }
    Ok((components, given.x.clone()))
}

/// The block, validated against the job.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for a bad spelling, number,
/// structure or combination; [`QError::Unsupported`] for a charged solute
/// or a range-separated functional.
#[allow(
    clippy::too_many_lines,
    reason = "one validation per member, in the block's order"
)]
pub(crate) fn resolve(spec: &JobSpec, given: &CosmoSacSpec) -> Result<Resolved> {
    if spec.mol.charge != 0 {
        return Err(QError::Unsupported {
            what: format!("{FIELD} on a solute of charge {}", spec.mol.charge),
            hint: Some(
                "COSMO-SAC is parameterised for neutral molecules only; drop the cosmosac \
                 block (the conductor surface and its sigma-profile still run)"
                    .into(),
            ),
        });
    }
    if crate::execute::select_functional(spec, &mut Vec::new())?
        .is_some_and(|(_, f)| f.range_separation().is_some())
    {
        return Err(QError::Unsupported {
            what: format!("{FIELD} with a range-separated functional"),
            hint: Some(
                "the components' surfaces are converged with the ordinary exchange-correlation \
                 contribution, which a range-separated hybrid is not; name a global functional"
                    .into(),
            ),
        });
    }
    let variant = given
        .variant
        .as_deref()
        .map(|v| {
            spelled(
                "variant",
                v,
                &[("sac2010", Variant::Sac2010), ("sac2002", Variant::Sac2002)],
            )
        })
        .transpose()?
        .unwrap_or_default();
    let refit = given
        .parameters
        .as_deref()
        .map(|p| {
            spelled(
                "parameters",
                p,
                &[("published", false), ("refit_rhf_631g", true)],
            )
        })
        .transpose()?
        .unwrap_or(false);
    if refit && variant != Variant::Sac2010 {
        return Err(invalid(
            "parameters",
            "the refit_rhf_631g constants are COSMO-SAC 2010's; name variant = \"sac2010\" or \
             the published constants"
                .into(),
        ));
    }
    let parameters = if refit {
        Parameters::refit_rhf_631g()
    } else {
        Parameters::published(variant)
    };
    let temperature = positive(
        "temperature",
        given.temperature.unwrap_or(DEFAULT_TEMPERATURE),
        ", in K",
    )?;
    let delta = given
        .sigma_scale_relative
        .unwrap_or(cosmosac::LEVEL_TRANSFER_SIGMA);
    if !(delta.is_finite() && (0.0..1.0).contains(&delta)) {
        return Err(invalid(
            "sigma_scale_relative",
            format!("a relative uncertainty is finite and in [0, 1); got {delta}"),
        ));
    }
    let defaults = ProfileSettings::default();
    let profile = ProfileSettings {
        bond_tolerance: positive(
            "bond_tolerance",
            given.bond_tolerance.unwrap_or(defaults.bond_tolerance),
            "",
        )?,
        min_segment_area: given.min_segment_area.unwrap_or(defaults.min_segment_area),
    };
    if !(profile.min_segment_area.is_finite() && profile.min_segment_area >= 0.0) {
        return Err(invalid(
            "min_segment_area",
            format!(
                "must be non-negative and finite, in square Angstrom; got {}",
                profile.min_segment_area
            ),
        ));
    }
    let log_p = given.log_p.unwrap_or(false);
    let mixture = given.mixture.as_ref().map(mixture).transpose()?;
    if !log_p && mixture.is_none() {
        return Err(invalid(
            "",
            "the block asks for nothing: set log_p = true, give a mixture, or both".into(),
        ));
    }
    let vapour_pressure = given
        .vapour_pressure
        .map(|p| positive("vapour_pressure", p, ", in Pa"))
        .transpose()?;
    let solvent_molar_volume = match (vapour_pressure, mixture.as_ref()) {
        (None, _) => {
            if given.solvent_molar_volume.is_some() {
                return Err(invalid(
                    "solvent_molar_volume",
                    "the solvent's molar volume is read with vapour_pressure only".into(),
                ));
            }
            None
        }
        (Some(_), Some((_, x))) => {
            if x[0] != 0.0 {
                return Err(invalid(
                    "vapour_pressure",
                    format!(
                        "the solvation free energy is the solute's at infinite dilution: \
                         give the solute mole fraction 0 (mixture.x[0]); got {}",
                        x[0]
                    ),
                ));
            }
            Some(positive(
                "solvent_molar_volume",
                given.solvent_molar_volume.ok_or_else(|| {
                    invalid(
                        "solvent_molar_volume",
                        "the free energy into a mixture needs the mixture's molar volume, in \
                         cm^3/mol, which COSMO-SAC does not predict"
                            .into(),
                    )
                })?,
                ", in cm^3/mol",
            )?)
        }
        (Some(_), None) => Some(positive(
            "solvent_molar_volume",
            given
                .solvent_molar_volume
                .unwrap_or(partition::WATER_MOLAR_VOLUME),
            ", in cm^3/mol",
        )?),
    };
    Ok(Resolved {
        variant,
        refit,
        parameters,
        temperature,
        uncertainty: UncertaintyModel {
            sigma_scale_relative: delta,
        },
        profile,
        log_p,
        mixture,
        vapour_pressure,
        solvent_molar_volume,
    })
}

/// The block written back fully resolved.
pub(crate) fn canonical(resolved: &Resolved) -> CosmoSacSpec {
    CosmoSacSpec {
        variant: Some(
            match resolved.variant {
                Variant::Sac2010 => "sac2010",
                Variant::Sac2002 => "sac2002",
            }
            .into(),
        ),
        parameters: Some(
            if resolved.refit {
                "refit_rhf_631g"
            } else {
                "published"
            }
            .into(),
        ),
        temperature: Some(resolved.temperature),
        sigma_scale_relative: Some(resolved.uncertainty.sigma_scale_relative),
        bond_tolerance: Some(resolved.profile.bond_tolerance),
        min_segment_area: Some(resolved.profile.min_segment_area),
        log_p: Some(resolved.log_p),
        mixture: resolved
            .mixture
            .as_ref()
            .map(|(components, x)| CosmoSacMixtureSpec {
                components: components
                    .iter()
                    .map(|c| match &c.structure {
                        Structure::Vendored => CosmoSacComponentSpec {
                            name: c.name.clone(),
                            geom: None,
                            format: None,
                        },
                        Structure::Given { geom, format } => CosmoSacComponentSpec {
                            name: c.name.clone(),
                            geom: Some(geom.clone()),
                            format: format.clone(),
                        },
                    })
                    .collect(),
                x: x.clone(),
            }),
        vapour_pressure: resolved.vapour_pressure,
        solvent_molar_volume: resolved.solvent_molar_volume,
    }
}

/// What a job's COSMO-SAC block adds to its cost, for the plan's text: one
/// self-consistent field in the conductor per further component (the
/// mixture's, then 1-octanol and water for `log P`), each component once.
/// Empty for a job without the block, or one whose block does not resolve
/// (the plan refuses that in its own words).
pub(crate) fn cost_text(spec: &JobSpec) -> String {
    let Some(resolved) = spec
        .method
        .continuum
        .as_ref()
        .and_then(|c| c.conductor.as_ref())
        .and_then(|c| c.cosmosac.as_ref())
        .and_then(|given| resolve(spec, given).ok())
    else {
        return String::new();
    };
    let mut names: Vec<String> = Vec::new();
    let mut keys: Vec<(String, String)> = Vec::new();
    let mut add = |name: &str, geometry: &str| {
        let key = (name.to_owned(), geometry.to_owned());
        if !keys.contains(&key) {
            keys.push(key);
            names.push(name.to_owned());
        }
    };
    if let Some((components, _)) = resolved.mixture.as_ref() {
        for component in components {
            add(&component.name, &component.geometry);
        }
    }
    if resolved.log_p {
        for name in ["1-octanol", "water"] {
            if let Some(frame) = vendored(name) {
                add(name, &frame);
            }
        }
    }
    if names.is_empty() {
        return String::new();
    }
    format!(
        " COSMO-SAC converges {} more self-consistent field{} in the conductor, one per \
         further component ({}), each at the job's level and cavity and memoised within the \
         process.",
        names.len(),
        if names.len() == 1 { "" } else { "s" },
        names.join(", ")
    )
}

/// The level every component's surface is converged at: the job's.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Level<'a> {
    /// The job.
    pub(crate) spec: &'a JobSpec,
    /// Its SCF settings.
    pub(crate) settings: qemicore_scf::ScfSettings,
    /// Its DFT grid.
    pub(crate) grid: Option<qemicore_dft::grid::GridSettings>,
    /// The basis it was built in (the largest rung of an extrapolation).
    pub(crate) basis: &'a str,
    /// Its cavity.
    pub(crate) cavity: CavitySettings,
    /// Its outlying-charge policy.
    pub(crate) outlying: OutlyingCorrection,
}

impl Level<'_> {
    /// What a component's surface depends on besides its structure.
    fn key(&self) -> String {
        let method = &self.spec.method;
        format!(
            "{}|{}|{}|{}|{:?}|{:?}|{:?}|{:?}",
            method.method,
            self.basis,
            method.functional,
            method
                .xc
                .as_ref()
                .and_then(|xc| serde_json::to_string(xc).ok())
                .unwrap_or_default(),
            self.settings,
            self.grid,
            self.cavity,
            self.outlying,
        )
    }

    /// Whether this is the level the `log P` benchmark was measured at.
    fn is_benchmark(&self) -> bool {
        let method = &self.spec.method;
        method.functional.is_empty()
            && method.xc.is_none()
            && matches!(method.method.to_ascii_uppercase().as_str(), "HF" | "RHF")
            && self.basis.eq_ignore_ascii_case("6-31G")
            && self.cavity == CavitySettings::default()
    }
}

/// The conductor surface of a neutral closed-shell component at `level`: a
/// restricted field converged in the conductor ([`conductor::settings`] on
/// the job's cavity, summed with the functional's term), then
/// [`conductor::run`] on its density; memoised in this process.
fn surface(ctx: &Ctx, level: &Level<'_>, component: &ComponentRequest) -> Result<ConductorSurface> {
    let key = format!(
        "{}\u{1f}{}\u{1f}{}",
        component.name,
        component.geometry,
        level.key()
    );
    if let Some(found) = SURFACES
        .lock()
        .ok()
        .and_then(|cache| cache.get(&key).cloned())
    {
        return Ok(found);
    }
    let ctx = ctx.child("cosmosac-component");
    ctx.check_cancelled()?;
    let mol = &component.molecule;
    let basis = BasisSet::build(level.basis, mol)?;
    let engine = MdEngine::new();
    let contribution = crate::execute::select_functional(level.spec, &mut Vec::new())?
        .map(|(_, functional)| {
            XcContribution::new(
                &ctx,
                mol,
                &basis,
                functional,
                level.grid.unwrap_or_default(),
            )
        })
        .transpose()?;
    let field = cpcm::run(
        &ctx,
        mol,
        &basis,
        &engine,
        conductor::settings(level.cavity),
    )?;
    let sum = contribution
        .as_ref()
        .map(|xc| {
            qemicore_solv::sum::Sum::new(vec![
                xc as &dyn FockContribution,
                &field as &dyn FockContribution,
            ])
        })
        .transpose()?;
    let term: &dyn FockContribution = match sum.as_ref() {
        Some(sum) => sum,
        None => &field,
    };
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: false,
        ..level.settings
    };
    let reference = qemicore_scf::rhf::run_with(&ctx, mol, &basis, &engine, settings, Some(term))?;
    let found = conductor::run(
        &ctx,
        mol,
        &basis,
        &Density::Restricted(&reference.density),
        level.cavity,
        reference.energy_total,
        level.outlying,
    )?;
    if let Ok(mut cache) = SURFACES.lock() {
        if cache.len() >= CACHE_CAPACITY {
            cache.clear();
        }
        cache.insert(key, found.clone());
    }
    Ok(found)
}

fn component_info(component: &Component, structure: &str, energy: f64) -> CosmoSacComponentInfo {
    CosmoSacComponentInfo {
        name: component.name.clone(),
        structure: structure.to_owned(),
        conductor_energy: energy,
        area: component.area,
        volume: component.volume,
        out_of_grid: component.out_of_grid,
    }
}

/// `RT` at `t` K, Hartree.
fn rt_hartree(t: f64) -> f64 {
    partition::GAS_CONSTANT_SI * t / 4184.0 * HARTREE_PER_KCAL_MOL
}

/// COSMO-SAC on the solute's conductor surface `solute`, with every other
/// component converged at `level`; the result block and the warning the
/// result carries.
///
/// # Errors
/// Cancellation; a component's SCF or surface; the model's own refusals.
#[allow(
    clippy::too_many_lines,
    reason = "the components, then each quantity the block asks for, in the block's order"
)]
pub(crate) fn run(
    ctx: &Ctx,
    resolved: &Resolved,
    solute: &ConductorSurface,
    level: &Level<'_>,
) -> Result<(CosmoSacInfo, Warning)> {
    let ctx = ctx.child("cosmosac");
    let p = &resolved.parameters;
    let build =
        |name: &str, s: &ConductorSurface| cosmosac::component(name, s, p, resolved.profile);
    let solute_component = build("solute", solute)?;
    let mut components = vec![component_info(
        &solute_component,
        "job",
        solute.total_energy,
    )];
    let mut warnings: Vec<String> = Vec::new();
    let mut absorb = |found: Vec<String>| {
        for w in found {
            if !warnings.contains(&w) {
                warnings.push(w);
            }
        }
    };

    let mut mixture_info = None;
    let mut mixture_infinite = None;
    if let Some((requests, x)) = resolved.mixture.as_ref() {
        let mut all = vec![solute_component.clone()];
        for request in requests {
            let s = surface(&ctx, level, request)?;
            let c = build(&request.name, &s)?;
            components.push(component_info(
                &c,
                match request.structure {
                    Structure::Vendored => "vendored",
                    Structure::Given { .. } => "given",
                },
                s.total_energy,
            ));
            all.push(c);
        }
        let report = cosmosac::run(
            &ctx,
            &cosmosac::Request {
                parameters: *p,
                components: &all,
                x,
                temperature: resolved.temperature,
                uncertainty: resolved.uncertainty,
            },
        )?;
        absorb(report.warnings.clone());
        if x[0] == 0.0 {
            mixture_infinite = Some((
                report.activity.ln_gamma[0],
                report.ln_gamma_sigma.as_ref().map(|s| s[0]),
            ));
        }
        mixture_info = Some(CosmoSacMixtureInfo {
            names: all.iter().map(|c| c.name.clone()).collect(),
            x: x.clone(),
            ln_gamma: report.activity.ln_gamma,
            ln_gamma_combinatorial: report.activity.combinatorial,
            ln_gamma_residual: report.activity.residual,
            ln_gamma_sigma: report.ln_gamma_sigma,
        });
    }

    let mut log_p_info = None;
    let mut water_component = None;
    if resolved.log_p {
        let mut pair = Vec::with_capacity(2);
        for name in ["1-octanol", "water"] {
            let request = vendored_request(name)?;
            let s = surface(&ctx, level, &request)?;
            let c = build(name, &s)?;
            components.push(component_info(&c, "vendored", s.total_energy));
            pair.push(c);
        }
        let found = cosmosac::octanol_water(
            &ctx,
            p,
            &solute_component,
            &pair[0],
            &pair[1],
            resolved.temperature,
            resolved.uncertainty,
        )?;
        absorb(found.warnings.clone());
        log_p_info = Some(CosmoSacLogPInfo {
            log_p: found.partition.log10_k,
            sigma: found.log10_k_sigma,
            ln_gamma_octanol: found.partition.ln_gamma_a,
            ln_gamma_water: found.partition.ln_gamma_b,
            transfer_free_energy: found.partition.transfer_free_energy,
            benchmark_rmse: found.benchmark_rmse,
            benchmark_level: BENCHMARK_LEVEL.to_owned(),
            benchmark_level_matches: level.is_benchmark(),
        });
        water_component = pair.pop();
    }

    let solvation = match (resolved.vapour_pressure, resolved.solvent_molar_volume) {
        (Some(vapour_pressure), Some(molar_volume)) => {
            let (solvent, ln_gamma, sigma) = match (mixture_infinite, water_component) {
                (Some((ln_gamma, sigma)), _) => ("mixture", ln_gamma, sigma),
                (None, Some(water)) => {
                    // The same order `partition::ln_gamma_infinite` uses:
                    // the phase's components, then the solute.
                    let report = cosmosac::run(
                        &ctx,
                        &cosmosac::Request {
                            parameters: *p,
                            components: &[water, solute_component.clone()],
                            x: &[1.0, 0.0],
                            temperature: resolved.temperature,
                            uncertainty: resolved.uncertainty,
                        },
                    )?;
                    (
                        "water",
                        report.activity.ln_gamma[1],
                        report.ln_gamma_sigma.as_ref().map(|s| s[1]),
                    )
                }
                (None, None) => {
                    return Err(QError::Internal {
                        location: "cosmosac::run".into(),
                        message: "a vapour pressure resolved with no solvent to dissolve into"
                            .into(),
                    });
                }
            };
            let free_energy = partition::solvation_free_energy(
                ln_gamma,
                vapour_pressure,
                molar_volume,
                resolved.temperature,
            )?;
            Some(CosmoSacSolvationInfo {
                free_energy,
                sigma: sigma.map(|s| s * rt_hartree(resolved.temperature)),
                solvent: solvent.to_owned(),
                ln_gamma_infinite: ln_gamma,
                vapour_pressure,
                molar_volume,
            })
        }
        _ => None,
    };

    let fitted = if resolved.refit {
        "refitted to a log P set on RHF/6-31G default-cavity surfaces"
    } else {
        "fitted to DMol3 VWN-BP/DNP conductor surfaces"
    };
    let applies_at_fit = resolved.refit && level.is_benchmark();
    let warning = Warning {
        code: LEVEL_TRANSFER_WARNING.into(),
        severity: Severity::Warning,
        stage: "cosmosac".into(),
        message: if applies_at_fit {
            format!(
                "the COSMO-SAC constants were {fitted}, this job's level, but on nine \
                 molecules: treat the result as a calibrated estimate (held-out log P RMSE \
                 {:.2}) with the level-transfer spread delta = {} beside it",
                cosmosac::LOGP_BENCHMARK_RMSE_REFIT,
                resolved.uncertainty.sigma_scale_relative
            )
        } else {
            format!(
                "the COSMO-SAC constants were {fitted}, not at this job's level and cavity: \
                 they are transferred, not refitted. Each number carries the level-transfer \
                 spread (sigma scaled by 1 -/+ {}); the log P benchmark RMSE applies only at \
                 its own level",
                resolved.uncertainty.sigma_scale_relative
            )
        },
    };
    Ok((
        CosmoSacInfo {
            variant: match resolved.variant {
                Variant::Sac2010 => "sac2010",
                Variant::Sac2002 => "sac2002",
            }
            .into(),
            parameters: if resolved.refit {
                "refit_rhf_631g"
            } else {
                "published"
            }
            .into(),
            temperature: resolved.temperature,
            sigma_scale: p.sigma_scale,
            sigma_scale_relative: resolved.uncertainty.sigma_scale_relative,
            components,
            mixture: mixture_info,
            log_p: log_p_info,
            solvation,
            warnings,
        },
        warning,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_vendored_conformer_parses_as_a_neutral_closed_shell() {
        let names = vendored_names();
        assert_eq!(names.len(), 18);
        for name in names {
            let frame = vendored(name).expect("frame");
            neutral("test", &frame, Some("xyz")).expect(name);
        }
        assert!(vendored("WATER").is_some());
        assert!(vendored("unobtainium").is_none());
    }
}
