//! Garza's solvation entropy: the translational, rotational and cavity
//! entropy of a solute in a liquid, replacing the gas-phase formulas.
//!
//! # Why the gas-phase entropy is wrong in solution
//!
//! A free energy in implicit solvent is routinely the gas-phase RRHO
//! correction plus a continuum solvation free energy. The continuum model is
//! fitted to free energies at one temperature, but the translational and
//! rotational entropy are still those of an ideal gas at 1 bar, where each
//! molecule has `kT/P` (about 41 nm³) to move in. In a liquid it has a cavity
//! of a few hundred Å³. Gas formulas therefore exaggerate the entropy lost
//! when two molecules become one, which is why association and bimolecular
//! barriers in solution come out too unfavourable. Garza (J. Chem. Theory
//! Comput. 15, 3204 (2019), arXiv:1901.11128) replaces the volume with a
//! physically defined cavity, shrinks the rotational freedom by the solute's
//! radius of gyration, and adds the entropy of forming the cavity, using
//! only the solvent's density, permittivity and thermal expansion — no
//! fitted parameter.
//!
//! # The model, eqs 2–12 and 25–33 of the paper
//!
//! - Solute and solvent molecular volumes `V_M`, `V_S` are union van der
//!   Waals volumes (Bondi radii; [`van_der_waals_volume`]).
//! - Free volume per solvent molecule `V_free = M_S/(N_A ρ) − V_S`; cavity
//!   `v_c = (V_M^{1/3} + V_free^{1/3})³`; hopping probability
//!   `x = max(V_free^{2/3} − V_M^{2/3}, 0)/(V_free^{2/3} + V_S^{2/3})`,
//!   neighbouring cavities `N_x = 4 (4π/3)^{2/3} r_c²/(V_free^{2/3} + V_S^{2/3})`
//!   with `r_c = (3v_c/4π)^{1/3}`, and accessible cavities
//!   `N_c = 1 + N_x (1/(1 − x) − 1)`.
//! - Translation: the gas Sackur–Tetrode entropy with `kT/P` replaced by
//!   `N_c v_c`, so `ΔS_t = k ln(N_c v_c P/kT)`.
//! - Rotation: the gas rigid rotor plus the translational entropy lost by
//!   confining the centroid to a sphere smaller by the radius of gyration
//!   (unweighted, about the geometric centre, eq 10):
//!   `ΔS_r = 3k ln(r'/r_c)`, `r' = max(r_c − r_g, r_free)`,
//!   `r_free = (3V_free/4π)^{1/3}`.
//! - Cavity (scaled-particle theory): `G_c = kT f(y, R)` with
//!   `f = −ln(1−y) + 3yR/(1−y) + [3y/(1−y) + (9/2)(y/(1−y))²] R²`,
//!   `R = (V_M/V_S)^{1/3}`, `y = (3/4π)(ε_r − 1)/(ε_r + 2)`.
//!   [`Cavity::Permittivity`] (the paper's `S_ε`) takes `S_c = −G_c/T`;
//!   [`Cavity::PermittivityExpansion`] (`S_εα`) keeps the expansion term of
//!   eqs 29–31, `S_c = −G_c/T + α k T y ∂f/∂y`.
//! - Concentration (eq 33): `ΔS_conc = k ln(c_gas/c_sol)` with `c_gas = P/kT`
//!   and `c_sol` the solution concentration — 1 M for a solute
//!   ([`Concentration::Molar`]) or `ρ/M` for a pure liquid
//!   ([`Concentration::PureLiquid`]).
//!
//! The paper's acentric-factor cavity model `S_ω` needs molecular surface
//! areas, minimum bounding boxes and the solvent's own radius of gyration;
//! it is not implemented. Its two printed rules that are ambiguous in the
//! extracted text are resolved here as follows, and stated so a reader can
//! check: the radius floor uses `r_free = (3V_free/4π)^{1/3}`, the expression
//! the paper's appendix defines; the reduced density carries the `3/(4π)`
//! factor exactly as eq 28 prints it — the factor with which the published
//! noble-gas and water entropies are reproduced (tests below).
//!
//! # What it reproduces and what it does not claim
//!
//! With the paper's own solvent constants (Garza 2019 SI Table 1, vendored
//! in [`SOLVENTS`]) the published `ΔS_ε`/`ΔS_εα` are reproduced to 0.1
//! cal/(mol K) for water in water and for Ne, Ar and Xe at their boiling
//! points. The model's own accuracy against experiment (MAE 2.2–2.4
//! cal/(mol K) over 110 solvation entropies) is the paper's, not measured
//! here. When the cavity is smaller than the solute's radius of gyration the
//! paper revises the rotational partition function with an "educated guess"
//! (its appendix); this module keeps the free rotor and reports
//! [`Solvation::confined_rotation`] instead. The enthalpy is the gas-phase
//! one: this is an entropy model, and the electrostatic solvation free
//! energy belongs to the continuum model the caller runs.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, JOULES_PER_HARTREE, METRES_PER_BOHR};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

use super::Thermochemistry;

/// Avogadro constant, exact in the 2019 SI.
const AVOGADRO: f64 = 6.022_140_76e23;

/// Default column spacing of the van der Waals volume quadrature, in bohr.
///
/// At 0.05 bohr the union volume of water changes by less than 0.1% against
/// 0.02 bohr, and Garza shows the entropy is insensitive to how molecular
/// volumes are defined (a 270% change of `V_S` moves `v_c` by about 20%).
pub const GRID_SPACING_BOHR: f64 = 0.05;

/// Largest number of quadrature columns accepted, which bounds the work.
const MAX_COLUMNS: usize = 1 << 24;

/// How the cavity-formation entropy is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cavity {
    /// Garza's `S_ε`: scaled-particle theory from the solvent's density and
    /// relative permittivity, neglecting the thermal-expansion term.
    Permittivity,
    /// Garza's `S_εα`: `S_ε` plus the thermal-expansion term. The default,
    /// because it has the lowest mean absolute error of the three models in
    /// the paper's benchmark (2.2 against 2.3 and 2.4 cal/(mol K)).
    #[default]
    PermittivityExpansion,
}

/// The solute concentration of the solution state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Concentration {
    /// A solute at this molarity, mol/L. The paper's convention for mixtures
    /// is 1 M.
    Molar(f64),
    /// The pure liquid: the solute is the solvent and its concentration is
    /// `ρ/M`.
    PureLiquid,
}

impl Default for Concentration {
    fn default() -> Self {
        Self::Molar(1.0)
    }
}

/// Controls of [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Cavity entropy model.
    pub cavity: Cavity,
    /// Solution-state concentration.
    pub concentration: Concentration,
    /// Column spacing of the volume quadrature, bohr.
    pub grid_spacing_bohr: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            cavity: Cavity::default(),
            concentration: Concentration::default(),
            grid_spacing_bohr: GRID_SPACING_BOHR,
        }
    }
}

/// The properties of a solvent the model needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solvent {
    /// Molar mass, g/mol.
    pub molar_mass_g_mol: f64,
    /// Mass density of the liquid, g/mL.
    pub density_g_ml: f64,
    /// Molecular (union van der Waals) volume of one solvent molecule, bohr³.
    pub molecular_volume_bohr3: f64,
    /// Relative permittivity.
    pub permittivity: f64,
    /// Isobaric volumetric thermal expansion coefficient, 1/K.
    pub expansion_per_k: f64,
}

/// One row of Garza's solvent table (SI Table 1 of the paper).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TabulatedSolvent {
    /// Name as printed in the table, lower case.
    pub name: &'static str,
    /// Composition as `(atomic number, count)`, used to check a supplied
    /// solvent geometry against the row.
    pub formula: &'static [(u32, u32)],
    /// Mass density, g/mL (at the boiling point for the noble gases and
    /// ethylene, otherwise at standard conditions).
    pub density_g_ml: f64,
    /// Pitzer acentric factor (kept for the `S_ω` model, not used here).
    pub acentric_factor: f64,
    /// Relative permittivity.
    pub permittivity: f64,
    /// Isobaric thermal expansion coefficient, `10⁻³ K⁻¹`. Zero where the
    /// paper had no value and assumed zero.
    pub expansion_1e3_per_k: f64,
}

const C: u32 = 6;
const H: u32 = 1;
const O: u32 = 8;

/// Solvent constants exactly as printed in Garza (2019), Supporting
/// Information Table 1 (density g/mL, acentric factor, relative
/// permittivity, thermal expansion 10⁻³ K⁻¹). Read 2026-11-09 from the
/// arXiv ancillary file `supporting_information.pdf` of arXiv:1901.11128.
/// The paper notes that α "was not available and was assumed as zero" for a
/// few solvents; those rows carry 0.0 here too.
pub const SOLVENTS: &[TabulatedSolvent] = &[
    row("ethylene", &[(C, 2), (H, 4)], 0.57, 0.089, 1.0, 2.40),
    row("i2", &[(53, 2)], 3.96, 0.229, 4.0, 0.00),
    row("cyclohexane", &[(C, 6), (H, 12)], 0.778, 0.212, 2.0, 1.21),
    row("benzene", &[(C, 6), (H, 6)], 0.88, 0.212, 2.3, 1.25),
    row("toluene", &[(C, 7), (H, 8)], 0.867, 0.263, 2.4, 1.08),
    row("m-xylene", &[(C, 8), (H, 10)], 0.86, 0.325, 2.4, 0.99),
    row("o-xylene", &[(C, 8), (H, 10)], 0.88, 0.31, 2.6, 0.00),
    row("n-pentane", &[(C, 5), (H, 12)], 0.626, 0.251, 1.4, 1.58),
    row("isopentane", &[(C, 5), (H, 12)], 0.616, 0.227, 1.8, 0.00),
    row("n-hexane", &[(C, 6), (H, 14)], 0.66, 0.299, 1.9, 1.41),
    row("n-octane", &[(C, 8), (H, 18)], 0.703, 0.398, 2.0, 1.14),
    row(
        "chloroform",
        &[(C, 1), (H, 1), (17, 3)],
        1.49,
        0.218,
        4.8,
        1.27,
    ),
    row(
        "dioxane",
        &[(C, 4), (H, 8), (O, 2)],
        0.796,
        0.307,
        2.3,
        1.12,
    ),
    row(
        "acetaldehyde",
        &[(C, 2), (H, 4), (O, 1)],
        0.788,
        0.303,
        21.1,
        1.69,
    ),
    row(
        "acetone",
        &[(C, 3), (H, 6), (O, 1)],
        0.784,
        0.304,
        20.7,
        1.43,
    ),
    row(
        "ethyl acetate",
        &[(C, 4), (H, 8), (O, 2)],
        0.81,
        0.329,
        6.0,
        1.38,
    ),
    row(
        "acetic acid",
        &[(C, 2), (H, 4), (O, 2)],
        1.05,
        0.447,
        6.2,
        1.10,
    ),
    row(
        "acetonitrile",
        &[(C, 2), (H, 3), (7, 1)],
        0.786,
        0.278,
        37.5,
        1.36,
    ),
    row(
        "methyl ether",
        &[(C, 2), (H, 6), (O, 1)],
        0.74,
        0.2,
        5.3,
        0.00,
    ),
    row(
        "ethyl ether",
        &[(C, 4), (H, 10), (O, 1)],
        0.713,
        0.281,
        4.3,
        1.60,
    ),
    row("he", &[(2, 1)], 0.13, -0.365, 1.1, -1.49),
    row("ne", &[(10, 1)], 1.21, -0.029, 1.5, 15.40),
    row("ar", &[(18, 1)], 1.40, 0.001, 1.5, 4.80),
    row("kr", &[(36, 1)], 2.41, 0.005, 1.7, 0.00),
    row("xe", &[(54, 1)], 2.94, 0.008, 1.9, 0.00),
    row("water", &[(H, 2), (O, 1)], 1.0, 0.344, 78.5, 0.21),
    row(
        "methanol",
        &[(C, 1), (H, 4), (O, 1)],
        0.796,
        0.556,
        32.6,
        1.09,
    ),
    row(
        "ethanol",
        &[(C, 2), (H, 6), (O, 1)],
        0.796,
        0.644,
        24.6,
        1.09,
    ),
    row(
        "propanol",
        &[(C, 3), (H, 8), (O, 1)],
        0.803,
        0.623,
        20.1,
        0.79,
    ),
    row(
        "isopropanol",
        &[(C, 3), (H, 8), (O, 1)],
        0.786,
        0.665,
        17.9,
        0.00,
    ),
    row(
        "butanol",
        &[(C, 4), (H, 10), (O, 1)],
        0.81,
        0.593,
        17.8,
        0.75,
    ),
    row(
        "isobutanol",
        &[(C, 4), (H, 10), (O, 1)],
        0.802,
        0.592,
        17.3,
        0.94,
    ),
];

const fn row(
    name: &'static str,
    formula: &'static [(u32, u32)],
    density_g_ml: f64,
    acentric_factor: f64,
    permittivity: f64,
    expansion_1e3_per_k: f64,
) -> TabulatedSolvent {
    TabulatedSolvent {
        name,
        formula,
        density_g_ml,
        acentric_factor,
        permittivity,
        expansion_1e3_per_k,
    }
}

/// The tabulated solvent of this name (case-insensitive), if any.
#[must_use]
pub fn tabulated(name: &str) -> Option<&'static TabulatedSolvent> {
    let wanted = name.trim().to_ascii_lowercase();
    SOLVENTS.iter().find(|s| s.name == wanted)
}

impl TabulatedSolvent {
    /// Complete the row with a solvent geometry: its molar mass (from the
    /// geometry's atomic masses, the same most-abundant-isotope table the
    /// gas-phase thermochemistry uses) and its union van der Waals volume.
    ///
    /// # Errors
    /// Refuses a geometry whose composition differs from the row's formula,
    /// and propagates [`van_der_waals_volume`] errors.
    pub fn with_geometry(&self, ctx: &Ctx, geometry: &Molecule, spacing: f64) -> Result<Solvent> {
        let mut counts: Vec<(u32, u32)> = Vec::new();
        for atom in &geometry.atoms {
            match counts.iter_mut().find(|(z, _)| *z == atom.z) {
                Some((_, n)) => *n += 1,
                None => counts.push((atom.z, 1)),
            }
        }
        let mut expected = self.formula.to_vec();
        counts.sort_unstable();
        expected.sort_unstable();
        if counts != expected {
            return Err(invalid(
                "solvent",
                format!(
                    "the geometry's composition {counts:?} is not {}'s {expected:?}",
                    self.name
                ),
            ));
        }
        Ok(Solvent {
            molar_mass_g_mol: molar_mass(geometry)?,
            density_g_ml: self.density_g_ml,
            molecular_volume_bohr3: van_der_waals_volume(ctx, geometry, spacing)?,
            permittivity: self.permittivity,
            expansion_per_k: self.expansion_1e3_per_k * 1e-3,
        })
    }
}

impl Solvent {
    fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("molar_mass_g_mol", self.molar_mass_g_mol),
            ("density_g_ml", self.density_g_ml),
            ("molecular_volume_bohr3", self.molecular_volume_bohr3),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(invalid(field, "must be positive and finite"));
            }
        }
        if !(self.permittivity.is_finite() && self.permittivity >= 1.0) {
            return Err(invalid("permittivity", "must be finite and at least 1"));
        }
        if !self.expansion_per_k.is_finite() {
            return Err(invalid("expansion_per_k", "must be finite"));
        }
        Ok(())
    }

    /// Number density of the liquid, molecules per bohr³.
    fn number_density(&self) -> f64 {
        let per_cm3 = self.density_g_ml * AVOGADRO / self.molar_mass_g_mol;
        per_cm3 * 1e6 * METRES_PER_BOHR.powi(3)
    }
}

/// The solution-phase entropy and its terms, all in Hartree per Kelvin.
#[derive(Debug, Clone, PartialEq)]
pub struct Solvation {
    /// Solute union van der Waals volume, bohr³.
    pub solute_volume_bohr3: f64,
    /// Free volume per solvent molecule, bohr³.
    pub free_volume_bohr3: f64,
    /// Cavity volume `v_c`, bohr³.
    pub cavity_volume_bohr3: f64,
    /// Accessible cavities `N_c` (1 when the solute cannot hop).
    pub accessible_cavities: f64,
    /// Cavity radius `r_c`, bohr.
    pub cavity_radius_bohr: f64,
    /// Solute radius of gyration (unweighted), bohr.
    pub gyration_radius_bohr: f64,
    /// Whether `r_c − r_g` fell below the free-volume radius, where the paper
    /// would also hinder the rotational partition function (not done here).
    pub confined_rotation: bool,
    /// `S_t(solution) − S_t(gas)`.
    pub translational: f64,
    /// Rotational confinement `S_t(r_c − r_g) − S_t(r_c)`.
    pub rotational: f64,
    /// Cavity-formation entropy `S_c`.
    pub cavity: f64,
    /// Standard-state concentration change `k ln(c_gas/c_sol)`.
    pub concentration: f64,
    /// `ΔS_solv`, the sum of the four terms above.
    pub solvation_entropy: f64,
    /// Total solution-phase entropy: gas entropy plus `ΔS_solv`.
    pub entropy: f64,
    /// `G − E_elec` in solution: the gas enthalpy correction minus `T S`.
    /// The continuum electrostatic solvation free energy is not included.
    pub gibbs: f64,
}

/// Union van der Waals volume of a molecule (Bondi-type radii of
/// [`qemicore_mol::radii::van_der_waals`]), bohr³.
///
/// Integrated column by column: on an `x, y` midpoint grid of the given
/// spacing, the union of the spheres' chords along `z` is computed exactly
/// and its length summed. The error is that of a 2D midpoint rule on the
/// projected thickness, well under 0.1% at the default spacing.
///
/// # Errors
/// Refuses an element without a tabulated radius, a nonpositive spacing, a
/// grid beyond 2²⁴ columns, memory exhaustion and cancellation.
pub fn van_der_waals_volume(ctx: &Ctx, molecule: &Molecule, spacing: f64) -> Result<f64> {
    ctx.check_cancelled()?;
    if !(spacing.is_finite() && spacing > 0.0) {
        return Err(invalid("grid_spacing_bohr", "must be positive and finite"));
    }
    let spheres = molecule
        .atoms
        .iter()
        .map(|a| {
            qemicore_mol::radii::van_der_waals(a.z)
                .map(|r| ([a.position.x, a.position.y, a.position.z], r))
                .ok_or_else(|| {
                    invalid(
                        "radii",
                        format!("no tabulated van der Waals radius for Z = {}", a.z),
                    )
                })
        })
        .collect::<Result<Vec<_>>>()?;
    if spheres.is_empty() {
        return Err(invalid("molecule", "no atoms"));
    }
    let bound = |k: usize, lower: bool| {
        spheres
            .iter()
            .map(|(p, r)| if lower { p[k] - r } else { p[k] + r })
            .fold(
                if lower {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                },
                |a, b| {
                    if lower { a.min(b) } else { a.max(b) }
                },
            )
    };
    let (x0, y0) = (bound(0, true), bound(1, true));
    let columns = |lo: f64, hi: f64| ((hi - lo) / spacing).ceil();
    let (nx, ny) = (columns(x0, bound(0, false)), columns(y0, bound(1, false)));
    if !(nx.is_finite() && ny.is_finite()) || nx * ny > MAX_COLUMNS as f64 {
        return Err(invalid(
            "grid_spacing_bohr",
            "the volume grid exceeds 2^24 columns",
        ));
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "both counts are finite, positive and bounded by 2^24 above"
    )]
    let (nx, ny) = (nx as usize, ny as usize);
    let _memory = Reservation::new(ctx, (spheres.len() * 48 + 4096) as u64)?;
    let mut chords: Vec<(f64, f64)> = Vec::with_capacity(spheres.len());
    let mut volume = 0.0;
    for i in 0..nx {
        ctx.check_cancelled()?;
        let x = x0 + (i as f64 + 0.5) * spacing;
        for j in 0..ny {
            let y = y0 + (j as f64 + 0.5) * spacing;
            chords.clear();
            for (p, r) in &spheres {
                let rho2 = (x - p[0]).powi(2) + (y - p[1]).powi(2);
                if rho2 < r * r {
                    let half = (r * r - rho2).sqrt();
                    chords.push((p[2] - half, p[2] + half));
                }
            }
            if chords.is_empty() {
                continue;
            }
            chords.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let (mut start, mut end) = chords[0];
            for &(a, b) in &chords[1..] {
                if a > end {
                    volume += end - start;
                    (start, end) = (a, b);
                } else {
                    end = end.max(b);
                }
            }
            volume += end - start;
        }
    }
    Ok(volume * spacing * spacing)
}

/// Molar mass in g/mol from the geometry's atomic masses.
fn molar_mass(molecule: &Molecule) -> Result<f64> {
    molecule
        .atoms
        .iter()
        .map(|a| qemicore_mol::element::mass(a.z))
        .sum()
}

/// Unweighted radius of gyration about the geometric centre (Garza eq 10).
fn gyration_radius(molecule: &Molecule) -> f64 {
    let n = molecule.atoms.len() as f64;
    let mut centre = [0.0; 3];
    for a in &molecule.atoms {
        centre[0] += a.position.x / n;
        centre[1] += a.position.y / n;
        centre[2] += a.position.z / n;
    }
    let sum: f64 = molecule
        .atoms
        .iter()
        .map(|a| {
            (a.position.x - centre[0]).powi(2)
                + (a.position.y - centre[1]).powi(2)
                + (a.position.z - centre[2]).powi(2)
        })
        .sum();
    (sum / n).sqrt()
}

/// Correct a gas-phase thermochemistry to the solution phase.
///
/// `gas` must be the [`super::run`] (or rotor-corrected harmonic) result for
/// `molecule` at the temperature and pressure the solution entropy is wanted
/// at; its translational term is moved from `kT/P` to the cavity volume, its
/// rotational, vibrational and electronic terms are kept, and the rotational
/// confinement, cavity and concentration terms are added.
///
/// # Errors
/// Refuses invalid solvent properties or settings (a concentration that is
/// not positive and finite, a reduced density outside `[0, 1)`), and
/// propagates volume-quadrature errors and cancellation.
pub fn run(
    ctx: &Ctx,
    molecule: &Molecule,
    gas: &Thermochemistry,
    solvent: &Solvent,
    settings: Settings,
) -> Result<Solvation> {
    ctx.check_cancelled()?;
    solvent.validate()?;
    let t = gas.conditions.temperature;
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * t;
    let k = BOLTZMANN_HARTREE_PER_KELVIN;
    let solute = van_der_waals_volume(ctx, molecule, settings.grid_spacing_bohr)?;
    let v_s = solvent.molecular_volume_bohr3;
    let n_s = solvent.number_density();
    let free = 1.0 / n_s - v_s;
    if !(free.is_finite() && free > 0.0) {
        return Err(invalid(
            "solvent",
            "the molecular volume exceeds the volume per molecule of the liquid",
        ));
    }
    let cube_root = f64::cbrt;
    let cavity_volume = (cube_root(solute) + cube_root(free)).powi(3);
    let two_thirds = |v: f64| cube_root(v).powi(2);
    let denominator = two_thirds(free) + two_thirds(v_s);
    let hopping = (two_thirds(free) - two_thirds(solute)).max(0.0) / denominator;
    let cavity_radius = cube_root(3.0 * cavity_volume / (4.0 * std::f64::consts::PI));
    let neighbours =
        4.0 * (4.0 * std::f64::consts::PI / 3.0).powf(2.0 / 3.0) * cavity_radius.powi(2)
            / denominator;
    let accessible = 1.0 + neighbours * (1.0 / (1.0 - hopping) - 1.0);

    // Translation: the gas volume per molecule is kT/P.
    let pascals_per_atomic = JOULES_PER_HARTREE / METRES_PER_BOHR.powi(3);
    let gas_volume = kt / (gas.conditions.pressure / pascals_per_atomic);
    let translational = k * (accessible * cavity_volume / gas_volume).ln();

    // Rotation: a centroid confined to a sphere shorter by the gyration radius.
    let gyration = gyration_radius(molecule);
    let free_radius = cube_root(3.0 * free / (4.0 * std::f64::consts::PI));
    let confined_rotation = cavity_radius - gyration < free_radius;
    let reduced = (cavity_radius - gyration)
        .max(free_radius)
        .min(cavity_radius);
    let rotational = 3.0 * k * (reduced / cavity_radius).ln();

    // Cavity: scaled-particle theory with the permittivity-derived density.
    let e = solvent.permittivity;
    let y = 3.0 / (4.0 * std::f64::consts::PI) * (e - 1.0) / (e + 2.0);
    if !(0.0..1.0).contains(&y) {
        return Err(invalid("permittivity", "reduced density outside [0, 1)"));
    }
    let ratio = cube_root(solute / v_s);
    let q = y / (1.0 - y);
    let f = -(1.0 - y).ln() + 3.0 * q * ratio + (3.0 * q + 4.5 * q * q) * ratio * ratio;
    let df = 1.0 / (1.0 - y)
        + 3.0 * ratio / (1.0 - y).powi(2)
        + (3.0 / (1.0 - y).powi(2) + 9.0 * y / (1.0 - y).powi(3)) * ratio * ratio;
    let cavity = match settings.cavity {
        Cavity::Permittivity => -k * f,
        Cavity::PermittivityExpansion => -k * f + solvent.expansion_per_k * k * t * y * df,
    };

    // Concentration: from the 1 bar gas to the solution state.
    let solution = match settings.concentration {
        Concentration::Molar(c) => {
            if !(c.is_finite() && c > 0.0) {
                return Err(invalid("concentration", "must be positive and finite"));
            }
            c * AVOGADRO * 1e3 * METRES_PER_BOHR.powi(3)
        }
        Concentration::PureLiquid => n_s,
    };
    let concentration = k * (1.0 / gas_volume / solution).ln();

    let solvation_entropy = translational + rotational + cavity + concentration;
    let entropy = gas.entropy.total() + solvation_entropy;
    let gibbs = gas.enthalpy - t * entropy;
    if ![solvation_entropy, entropy, gibbs, accessible]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(QError::Numeric {
            operation: "thermo.solvation".into(),
            message: "non-finite solvation entropy".into(),
        });
    }
    ctx.check_cancelled()?;
    Ok(Solvation {
        solute_volume_bohr3: solute,
        free_volume_bohr3: free,
        cavity_volume_bohr3: cavity_volume,
        accessible_cavities: accessible,
        cavity_radius_bohr: cavity_radius,
        gyration_radius_bohr: gyration,
        confined_rotation,
        translational,
        rotational,
        cavity,
        concentration,
        solvation_entropy,
        entropy,
        gibbs,
    })
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("thermo.solvation.{field}"),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
