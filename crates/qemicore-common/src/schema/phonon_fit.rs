//! The opt-in members of a finite-displacement phonon job beyond the
//! harmonic force constants (`cell.phonons`), and the records they add to
//! its result (`plane_wave.phonons`).
//!
//! Each block is absent by default, and absent it changes nothing: the job
//! keeps the document, the identity and the numbers it had. Present, the job
//! writes it back with every default spelled out. The methods are those of
//! `qemicore_opt::phonons`: `regression` (force constants of orders one to
//! four fitted to forces of any displacement set), `invariance` (rotational
//! invariance and equilibrium of a two-dimensional crystal), `convergence`
//! (the displacement amplitude as a measured rung), `qha` (the
//! quasi-harmonic approximation), `tdep` (effective force constants at a
//! temperature) and `conductivity` (three-phonon relaxation-time thermal
//! conductivity).

use serde::{Deserialize, Serialize};

use super::cell::{PhononModes, PhononThermodynamics};
use super::error_term::ErrorTerm;

/// Force constants fitted by least squares to the forces of a displacement
/// design (`qemicore_opt::phonons::regression`), instead of differenced one
/// displaced atom at a time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononRegressionSpec {
    /// `"systematic"` (the default): each home-cell atom by `±step_bohr`
    /// along each axis, the finite-displacement set, which the fit
    /// reproduces to round-off. `"random"`: every supercell atom by
    /// `amplitude_bohr` in a random direction, `count` configurations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design: Option<String>,
    /// Length of every atom's displacement of a random design, in Bohr.
    /// Absent, `cell.phonons.step_bohr`. Refused with the systematic design.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amplitude_bohr: Option<f64>,
    /// Random configurations, before pairing. Required by the random
    /// design, which has no default count; refused with the systematic one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u32>,
    /// Whether each random configuration is followed by its negative, which
    /// cancels the odd orders from a harmonic fit. Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs: Option<bool>,
    /// Seed of the random design's generator. Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The orders fitted together, each at most once; the second is
    /// required. Default: the second alone, no cutoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orders: Option<Vec<CellPhononOrderSpec>>,
    /// Ridge term added to the scaled normal matrix, dimensionless. Default
    /// 0: plain least squares, which refuses data that do not determine
    /// every free parameter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge: Option<f64>,
}

/// One order of the force-constant expansion to fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononOrderSpec {
    /// 1 (the force at the undisplaced structure) to 4.
    pub order: u32,
    /// Largest nearest-image distance between two atoms of a cluster, in
    /// Bohr; absent, every cluster of the supercell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff_bohr: Option<f64>,
}

/// Rotational invariance and equilibrium imposed on the second-order force
/// constants of a two-dimensional crystal at zero stress
/// (`qemicore_opt::phonons::invariance`). Every member defaults to true.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononInvarianceSpec {
    /// The acoustic sum rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acoustic_sum: Option<bool>,
    /// Born–Huang rotational invariance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotational: Option<bool>,
    /// Huang's zero-stress conditions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equilibrium: Option<bool>,
}

/// The displacement amplitude as a measured rung
/// (`qemicore_opt::phonons::convergence::compare_amplitudes`): the force
/// constants computed again at a second amplitude, and the change of the
/// frequencies at the supercell's commensurate wave vectors and of the free
/// energy on the job's mesh reported as `numeric` error terms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononConvergenceSpec {
    /// The second displacement (the step, or a random design's amplitude),
    /// in Bohr: smaller or larger than the job's own, never equal. No
    /// default.
    pub amplitude_bohr: f64,
}

/// The quasi-harmonic approximation (`qemicore_opt::phonons::qha`): the
/// phonons at several volumes of the cell, each with its internal
/// coordinates relaxed at that volume, turned into `V(T)`, `G`, `B_T`,
/// `B′`, the thermal expansion, `C_p` and the Grüneisen parameter. Give
/// `volumes_bohr3`, or `volume_range` with `volume_count`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononQhaSpec {
    /// Volumes of the primitive cell, in Bohr³, at least four, distinct.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volumes_bohr3: Option<Vec<f64>>,
    /// Smallest and largest volume as fractions of the input cell's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_range: Option<[f64; 2]>,
    /// Volumes spaced evenly over `volume_range`, at least four.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_count: Option<u32>,
    /// External pressure, in GPa. Default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_gpa: Option<f64>,
    /// Whether the internal coordinates are relaxed at each volume, the
    /// cell held (`qemicore_opt::cell` on the forces). Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relax: Option<bool>,
    /// Force threshold of that relaxation, in Hartree per Bohr. Default the
    /// cell driver's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_force_ha_per_bohr: Option<f64>,
}

/// Temperature-dependent effective force constants
/// (`qemicore_opt::phonons::tdep`): configurations drawn from the current
/// harmonic model at the temperature, their forces fitted, the fit mixed in,
/// until the frequencies at the commensurate wave vectors settle. The
/// harmonic force constants of the job start the loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononTdepSpec {
    /// Temperature, in Kelvin. No default.
    pub temperature_k: f64,
    /// Configurations per iteration, before pairing. No default.
    pub count: u32,
    /// Largest number of iterations. Default 20.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Fraction of each new fit mixed into the force constants sampled
    /// from, in `(0, 1]`. Default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixing: Option<f64>,
    /// Frequency change at which the loop stops, in cm⁻¹. Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_cm1: Option<f64>,
    /// Whether each configuration is followed by its negative. Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs: Option<bool>,
    /// Bose–Einstein amplitudes when true (the default), classical ones
    /// when false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<bool>,
    /// Lowest `|ω|` a mode is sampled at, in cm⁻¹. Default 20.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor_cm1: Option<f64>,
    /// Seed of the first iteration's generator; iteration `i` uses
    /// `seed + i`. Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// The three-phonon lattice thermal conductivity in the relaxation-time
/// approximation (`qemicore_opt::phonons::conductivity`), from the second-
/// and third-order force constants of `cell.phonons.regression`, which must
/// fit the third order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellPhononConductivitySpec {
    /// Divisions of the uniform wave-vector mesh, Γ included. No default.
    pub mesh: [u32; 3],
    /// Gaussian width of the energy-conserving delta, in Hartree. No
    /// default: it must shrink with the mesh spacing.
    pub smearing_ha: f64,
    /// Temperatures, in Kelvin, each positive. Default: the positive
    /// temperatures of `cell.phonons.temperatures_k`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperatures_k: Option<Vec<f64>>,
    /// Whether the coherence term of the Wigner transport equation is
    /// added. Default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wigner: Option<bool>,
}

/// Counts of one order of a fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononRegressionOrder {
    /// The order.
    pub order: usize,
    /// The cluster cutoff used, in Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff_bohr: Option<f64>,
    /// Clusters of the supercell represented.
    pub clusters: usize,
    /// Orbits with at least one parameter.
    pub orbits: usize,
    /// Parameters after the space group and exchange symmetry.
    pub symmetry_parameters: usize,
    /// Parameters after the sum rule as well.
    pub free_parameters: usize,
    /// Home-anchored force constants of an order above two.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entries: Option<usize>,
    /// Largest `|Σ Φ(a₁…aₙ)|` over the home-anchored tuples of an order
    /// above two, in Hartree per Bohrⁿ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acoustic_sum_residual: Option<f64>,
}

/// How well a least-squares fit of force constants describes its forces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononRegressionReport {
    /// `"systematic"`, `"random"` or, inside a `tdep` record, `"sampled"`.
    pub design: String,
    /// Configurations fitted.
    pub configurations: usize,
    /// Force components fitted, `3 N_super` per configuration.
    pub equations: usize,
    /// Per-order counts.
    pub orders: Vec<PhononRegressionOrder>,
    /// Free parameters over all orders.
    pub free_parameters: usize,
    /// Rank of the scaled normal matrix.
    pub rank: usize,
    /// Largest over smallest kept eigenvalue of the scaled normal matrix,
    /// ridge included.
    pub condition: f64,
    /// The ridge term used.
    pub ridge: f64,
    /// Root mean square of the force components fitted, Hartree per Bohr.
    pub force_rms_ha_per_bohr: f64,
    /// Root mean square of the residual components, Hartree per Bohr.
    pub residual_rms_ha_per_bohr: f64,
    /// `‖F − G y‖ / ‖F‖`.
    pub relative_residual: f64,
    /// Largest residual component, Hartree per Bohr.
    pub largest_residual_ha_per_bohr: f64,
    /// Largest standard error of a second-order force constant of an orbit
    /// representative, Hartree per Bohr², the ordinary-least-squares
    /// estimate from the residual variance (uncorrelated residuals assumed);
    /// absent when no degree of freedom is left for the variance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_order_sigma_ha_per_bohr2: Option<f64>,
    /// Largest displacement of any atom in any configuration, Bohr.
    pub largest_displacement_bohr: f64,
    /// Largest component of the fitted force at the undisplaced structure,
    /// when order one was fitted, Hartree per Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_force_ha_per_bohr: Option<f64>,
    /// The force at the undisplaced structure, largest component, Hartree
    /// per Bohr: fitted with order one, otherwise the mean force over the
    /// configurations.
    pub residual_force_ha_per_bohr: f64,
    /// Space-group operations used (one, the identity, without
    /// `cell.phonons.symmetry = "detect"`).
    pub operations: usize,
    /// Largest distance by which an operation misses an atom, Bohr.
    pub symmetry_residual_bohr: f64,
}

/// Defects of a set of force constants against the invariance conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononInvarianceDefects {
    /// Largest acoustic-sum violation, Hartree per Bohr².
    pub acoustic_sum: f64,
    /// Largest Born–Huang violation, Hartree per Bohr.
    pub rotational: f64,
    /// Largest Huang violation, Hartree.
    pub equilibrium: f64,
}

/// What imposing the invariance conditions changed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononInvarianceResult {
    /// Whether the acoustic sum rule was imposed.
    pub acoustic_sum: bool,
    /// Whether rotational invariance was imposed.
    pub rotational: bool,
    /// Whether the zero-stress conditions were imposed.
    pub equilibrium: bool,
    /// Defects of the force constants before.
    pub before: PhononInvarianceDefects,
    /// Defects after.
    pub after: PhononInvarianceDefects,
    /// Largest change of any force constant, Hartree per Bohr².
    pub largest_change: f64,
    /// Frobenius norm of the change over that of the force constants.
    pub relative_change: f64,
    /// Condition rows.
    pub conditions: usize,
    /// Independent ones.
    pub rank: usize,
}

/// The change of the vibrational free energy at one temperature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononFreeEnergyChange {
    /// Temperature, Kelvin.
    pub temperature_k: f64,
    /// `F` at the larger amplitude minus `F` at the smaller, Hartree per
    /// primitive cell.
    pub change_ha: f64,
}

/// The displacement amplitude as a measured rung.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononAmplitudeConvergence {
    /// The smaller displacement, Bohr.
    pub smaller_bohr: f64,
    /// The larger displacement, Bohr.
    pub larger_bohr: f64,
    /// Ground states of displaced supercells the second amplitude added.
    pub evaluations: usize,
    /// Wave vectors the frequencies were compared at: the supercell's
    /// commensurate ones.
    pub probe_points: usize,
    /// Largest `|ħω_larger − ħω_smaller|`, Hartree.
    pub frequency_change_ha: f64,
    /// The wave vector of that change, reduced coordinates.
    pub frequency_change_q: [f64; 3],
    /// The mode index of that change, in ascending order at that point.
    pub frequency_change_mode: usize,
    /// Root mean square of the change, Hartree.
    pub frequency_change_rms_ha: f64,
    /// The change of the free energy at each temperature; empty when
    /// `free_energy_refused` says why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free_energy: Vec<PhononFreeEnergyChange>,
    /// Why no free-energy change is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_energy_refused: Option<String>,
    /// The measured terms, as the budget carries them: the frequency term
    /// first, then one free-energy term per temperature.
    pub terms: Vec<ErrorTerm>,
}

/// One volume of a quasi-harmonic scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononQhaVolume {
    /// Volume of the primitive cell, Bohr³.
    pub volume_bohr3: f64,
    /// Factor the input lattice vectors were scaled by.
    pub scale: f64,
    /// Static free energy of the primitive cell at that volume, its
    /// internal coordinates relaxed, Hartree.
    pub energy_ha: f64,
    /// Whether the internal coordinates were relaxed.
    pub relaxed: bool,
    /// Largest force on an atom of the structure the phonons were computed
    /// at, Hartree per Bohr.
    pub max_force_ha_per_bohr: f64,
    /// Ground states of that relaxation.
    pub relaxation_evaluations: usize,
    /// Ground states of displaced supercells at that volume.
    pub evaluations: usize,
    /// The modes at the zone centre.
    pub gamma: PhononModes,
    /// Harmonic thermodynamics per primitive cell at that volume.
    pub thermodynamics: PhononThermodynamics,
}

/// The quasi-harmonic state at one temperature, per primitive cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononQhaState {
    /// Temperature, Kelvin.
    pub temperature_k: f64,
    /// Equilibrium volume `V(T)`, Bohr³.
    pub volume_bohr3: f64,
    /// Gibbs energy `min_V [E + F_vib + pV]`, Hartree.
    pub gibbs_energy_ha: f64,
    /// Isothermal bulk modulus at `V(T)`, GPa.
    pub bulk_modulus_gpa: f64,
    /// Its pressure derivative.
    pub bulk_derivative: f64,
    /// Volumetric thermal expansion coefficient, per Kelvin.
    pub thermal_expansion_per_k: f64,
    /// Vibrational entropy at `V(T)`, Hartree per Kelvin.
    pub entropy_ha_per_k: f64,
    /// Heat capacity at constant volume, Hartree per Kelvin.
    pub heat_capacity_volume_ha_per_k: f64,
    /// Heat capacity at constant pressure, Hartree per Kelvin.
    pub heat_capacity_pressure_ha_per_k: f64,
    /// Thermodynamic Grüneisen parameter; zero when `C_v` is.
    pub gruneisen: f64,
    /// Root-mean-square residual of the equation-of-state fit, Hartree.
    pub fit_residual_ha: f64,
}

/// The quasi-harmonic approximation over a volume scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononQhaResult {
    /// External pressure, GPa.
    pub pressure_gpa: f64,
    /// Every volume of the scan, in ascending order.
    pub volumes: Vec<PhononQhaVolume>,
    /// One state per temperature of `cell.phonons.temperatures_k`; empty
    /// when `refused` says why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<PhononQhaState>,
    /// Why no state is reported: a volume with imaginary modes, or a free
    /// energy whose minimum lies outside the scanned volumes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
    /// What the states do not contain, verbatim from the method.
    pub omitted: Vec<String>,
}

/// One iteration of the self-consistent sampling loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononTdepIteration {
    /// Largest frequency change at the commensurate wave vectors between
    /// the force constants sampled from and the fit, Hartree.
    pub change_ha: f64,
    /// Lowest frequency of the fit there, Hartree; negative when imaginary.
    pub lowest_ha: f64,
    /// Imaginary modes of the fit there.
    pub imaginary_modes: usize,
    /// Configurations fitted.
    pub configurations: usize,
    /// `‖F − G y‖ / ‖F‖` of the fit.
    pub relative_residual: f64,
    /// Largest standard error of a second-order force constant, Hartree per
    /// Bohr², when the fit left degrees of freedom for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_order_sigma_ha_per_bohr2: Option<f64>,
}

/// Effective force constants at a temperature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononTdepResult {
    /// Temperature, Kelvin.
    pub temperature_k: f64,
    /// Whether the last frequency change was within the tolerance; when not,
    /// that change is the self-consistency error left.
    pub converged: bool,
    /// Ground states of displaced supercells over all iterations.
    pub evaluations: usize,
    /// Every iteration, in order.
    pub iterations: Vec<PhononTdepIteration>,
    /// The effective modes at the zone centre.
    pub gamma: PhononModes,
    /// The last fit.
    pub report: PhononRegressionReport,
}

/// The lattice thermal conductivity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhononConductivityResult {
    /// Divisions of the wave-vector mesh.
    pub mesh: [u32; 3],
    /// Gaussian width of the energy-conserving delta, Hartree.
    pub smearing_ha: f64,
    /// Temperatures, Kelvin.
    pub temperatures_k: Vec<f64>,
    /// Relaxation-time conductivity tensor per temperature, W/(m K).
    pub kappa_w_per_m_k: Vec<[[f64; 3]; 3]>,
    /// Coherence term per temperature, W/(m K), with `wigner = true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence_w_per_m_k: Option<Vec<[[f64; 3]; 3]>>,
    /// Modes excluded as zero modes.
    pub excluded_modes: usize,
    /// Modes with no scattering channel at some temperature, left out.
    pub unscattered_modes: usize,
    /// What these results do not contain, verbatim from the method.
    pub omitted: Vec<String>,
}
