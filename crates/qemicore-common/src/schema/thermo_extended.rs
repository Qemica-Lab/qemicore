//! The opt-in thermochemistry members of a molecular frequency job
//! (`engine.thermo`) beyond the rigid-rotor/harmonic-oscillator conditions:
//! automatic torsion detection feeding the hindered-rotor scans, Garza's
//! solvation entropy, and a published scale-factor table with its
//! uncertainty — and the records they add to `thermo`.
//!
//! Each is absent by default, and absent it changes nothing: the job keeps
//! the document, the identity and the numbers it had. Present, the job writes
//! it back with every default spelled out. The methods are those of
//! `qemicore_opt::thermo`: `rotor::torsions`, `solvation` and `scaling`.

use serde::{Deserialize, Serialize};

use super::rotor::RotorTolerances;

/// Automatic hindered-rotor selection (`engine.thermo.torsions`).
///
/// The rotatable single bonds are found from the geometry, each is assigned
/// the normal mode carrying most of its torsion, and every torsion assigned a
/// mode becomes one fresh rigid scan of `engine.thermo.rotor_scans` with the
/// numerical controls of `scan`; the existing scan and replacement path then
/// runs. Native analytic frequency jobs only, as explicit scans are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TorsionDetectionSpec {
    /// The numerical controls every generated scan takes.
    pub scan: RotorScanTemplate,
    /// Treat methyl-like tops (CH₃, NH₂, …) as rotors. Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_methyl_like: Option<bool>,
    /// Treat single terminal-hydrogen tops (O–H, S–H, …) as rotors.
    /// Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_terminal_hydrogen: Option<bool>,
    /// Smallest squared overlap that assigns a mode to a torsion. Default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_overlap: Option<f64>,
    /// Highest wavenumber a replaced mode may have, cm⁻¹. Default 600.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wavenumber: Option<f64>,
}

/// The numerical members of a rigid rotor scan, shared by every generated
/// scan (the members of `RotorScanSpec` other than the torsion's own axis,
/// bonds, charges, mode and symmetry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorScanTemplate {
    /// Three to sixteen increasing odd model grids in the native scan domain.
    pub grids: Vec<usize>,
    /// Potential harmonic count, fixed across grids.
    pub potential_harmonics: usize,
    /// Inertia harmonic count, fixed across grids.
    pub inertia_harmonics: usize,
    /// Training/midpoint/closure potential-fit threshold, Hartree.
    pub fit_tolerance_hartree: f64,
    /// Independent sampled inertia-fit threshold relative to reference inertia.
    pub inertia_fit_tolerance: f64,
    /// Cross-grid potential-envelope and electronic-reference drift limit, Hartree.
    pub potential_tolerance_hartree: f64,
    /// Cross-grid inertia envelope / first reference inertia.
    pub inertia_tolerance: f64,
    /// Three to sixteen increasing angular cutoffs.
    pub cutoffs: Vec<u32>,
    /// First of three independent quadrature grids at each cutoff.
    pub quadrature_points: usize,
    /// Quadrature Hamiltonian-entry and level threshold, Hartree.
    pub quadrature_energy_tolerance_hartree: f64,
    /// Quadrature weighted-overlap entry threshold.
    pub quadrature_overlap_tolerance: f64,
    /// Inner and cross-grid all-observable limits at the job temperature.
    pub tolerances: RotorTolerances,
}

/// Garza's solvation entropy (`engine.thermo.solvation`): the translational,
/// rotational and cavity entropy of the solute in a liquid, replacing the
/// gas-phase translation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SolvationEntropySpec {
    /// A solvent of Garza's table (2019, SI Table 1), by name: `water`,
    /// `methanol`, `acetonitrile`, the noble gases, …. Required: a C-PCM job
    /// names its solvent only by a dielectric constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent: Option<String>,
    /// The solvent molecule's geometry, for its van der Waals volume and
    /// molar mass. Required for every solvent but water and the noble gases,
    /// whose geometry is built in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent_geom: Option<String>,
    /// `"permittivity-expansion"` (the default, Garza's `S_εα`) or
    /// `"permittivity"` (`S_ε`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cavity: Option<String>,
    /// Solute concentration of the solution state, mol/L. Default 1.
    /// Refused beside `pure_liquid`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concentration_molar: Option<f64>,
    /// The solute is the pure liquid (concentration `ρ/M`). Default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pure_liquid: Option<bool>,
    /// Column spacing of the van der Waals volume quadrature, bohr.
    /// Default 0.05.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_spacing_bohr: Option<f64>,
}

/// A published frequency scale factor (`engine.thermo.scale_table`), looked
/// up by level of theory and applied to the thermochemistry with its
/// uncertainty propagated into `thermo.uncertainty`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ScaleTableSpec {
    /// Method as the table prints it (`HF`, `B3LYP`, `wB97X-D`, …). Absent:
    /// the job's functional, else `HF` for a Hartree–Fock job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Basis set as the table prints it. Absent: the job's basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
    /// `"cccbdb"` or `"kesharwani-brauer-martin-2015"`. Required only when
    /// both sources list the level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// One detected torsion and what was decided for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct TorsionInfo {
    /// Oriented bridge: the second pivot's side rotates.
    pub axis: [usize; 2],
    /// Atoms of the rotating top, including the second pivot.
    pub moving_atoms: Vec<usize>,
    /// `general`, `methyl-like` or `terminal-hydrogen`.
    pub kind: String,
    /// Equivalent minima per turn; absent when a top was unresolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_number: Option<u32>,
    /// Reduced moment of inertia, electron-mass bohr².
    pub reduced_inertia_au: f64,
    /// `replace`, `below-overlap`, `above-wavenumber`, `imaginary`,
    /// `mode-taken`, or `symmetry-unresolved` (assigned a mode, but not
    /// scanned because its divisor is unknown).
    pub decision: String,
    /// The assigned mode, for `replace` and `symmetry-unresolved`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<usize>,
    /// The three largest `[mode, squared overlap]`, descending.
    pub leading: Vec<(usize, f64)>,
    /// Sum of squared overlaps over all modes.
    pub captured: f64,
}

/// A bonded pair considered and refused as a torsion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RejectedBondInfo {
    /// The pair, ascending.
    pub atoms: [usize; 2],
    /// `ring`, `terminal`, `linear`, `multiple-bond` or `kind-disabled`.
    pub reason: String,
}

/// The automatic torsion plan (`thermo.torsions`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct TorsionPlanBlock {
    /// Perceived bonds as `[i, j, order]`, every order 1.
    pub bonds: Vec<[usize; 3]>,
    /// Every rotatable bond with its decision.
    pub torsions: Vec<TorsionInfo>,
    /// Bonds refused, with the reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected: Vec<RejectedBondInfo>,
    /// Modes handed to the scans, ascending.
    pub scanned_modes: Vec<usize>,
}

/// Garza's solvation entropy (`thermo.solvation`). Entropies in Hartree/K,
/// energies in Hartree, volumes in bohr³.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SolvationEntropyBlock {
    /// The solvent.
    pub solvent: String,
    /// Where its geometry came from: `built-in` or `solvent_geom`.
    pub solvent_geometry: String,
    /// `permittivity-expansion` or `permittivity`.
    pub cavity_model: String,
    /// Solute concentration, mol/L; absent for the pure liquid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concentration_molar: Option<f64>,
    /// Solvent union van der Waals volume.
    pub solvent_volume_bohr3: f64,
    /// Solute union van der Waals volume.
    pub solute_volume_bohr3: f64,
    /// Free volume per solvent molecule.
    pub free_volume_bohr3: f64,
    /// Cavity volume `v_c`.
    pub cavity_volume_bohr3: f64,
    /// Accessible cavities `N_c`.
    pub accessible_cavities: f64,
    /// Cavity radius, bohr.
    pub cavity_radius_bohr: f64,
    /// Solute radius of gyration (unweighted), bohr.
    pub gyration_radius_bohr: f64,
    /// Whether the cavity was smaller than the gyration radius allows, where
    /// the paper would also hinder rotation (not done).
    pub confined_rotation: bool,
    /// `S_t(solution) − S_t(gas)`.
    pub translational: f64,
    /// Rotational confinement.
    pub rotational: f64,
    /// Cavity-formation entropy.
    pub cavity: f64,
    /// Standard-state concentration change.
    pub concentration: f64,
    /// `ΔS_solv`, the four terms summed.
    pub solvation_entropy: f64,
    /// Solution-phase entropy: the gas entropy plus `ΔS_solv`.
    pub entropy: f64,
    /// `G − E_elec` in solution, without the continuum electrostatic term.
    pub gibbs: f64,
}

/// The scale factor applied (`thermo.scale_table`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ScaleTableBlock {
    /// Method as the table prints it.
    pub method: String,
    /// Basis as the table prints it.
    pub basis: String,
    /// `cccbdb` or `kesharwani-brauer-martin-2015`.
    pub source: String,
    /// Citation of the source.
    pub citation: String,
    /// The fundamental factor, applied to thermal populations and entropy.
    pub frequency_scale: f64,
    /// The zero-point factor, where the source has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zpe_scale: Option<f64>,
    /// The published spread of the fundamental factor, in words with its unit.
    pub uncertainty: String,
}
