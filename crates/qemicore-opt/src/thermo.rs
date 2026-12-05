//! Thermochemistry in the rigid-rotor / harmonic-oscillator approximation.
//! Modified 2026-09-28: share native vector storage pricing with owned consumers.
//!
//! # What this turns an energy into
//!
//! An electronic energy answers almost no chemical question on its own. "Is
//! this reaction favourable" is a question about **Gibbs free energy**, which
//! needs the zero-point energy, the thermal population of every vibrational
//! mode, and the entropy of translation, rotation and vibration. Put plainly:
//! without free energies the platform cannot answer the most common
//! question asked of a chemistry code.
//!
//! Every ingredient already existed and none of them was assembled: masses in
//! `qemicore_mol::element`, frequencies in [`crate::vibrations`], and — the
//! piece that was actually missing until recently — the rotational symmetry
//! number, which comes from the *full* point group and not from the abelian
//! subgroup an SCF can use.
//!
//! # The approximation, and it is a strong one
//!
//! RRHO treats a molecule as a rigid body that rotates and a set of independent
//! harmonic oscillators that vibrate, with translation as an ideal gas. Three
//! consequences worth stating before any number is believed:
//!
//! - **Real modes are anharmonic.** Harmonic frequencies from a Hartree–Fock
//!   surface are often too high. A caller may supply a uniform frequency scale
//!   for thermochemical corrections and independently override the ZPE scale;
//!   no factor is selected automatically or
//!   calibrated by this engine. The default is one (unscaled).
//! - **Low-frequency modes break it.** The harmonic entropy of a mode diverges
//!   as its frequency goes to zero — `S_vib → −k ln(hν/kT)` — so a torsion at
//!   10 cm⁻¹ contributes an entropy that is large, wrong, and confidently
//!   reported. This is not a small correction: it is the reason quasi-RRHO
//!   exists. A warning names it below [`LOW_FREQUENCY_WARNING`].
//! - **The electronic partition function is the spin multiplicity**, which
//!   assumes no low-lying electronic states. True for most closed-shell
//!   organics and false for many transition-metal complexes, where it is the
//!   dominant error in the entropy.
//!
//! # Units
//!
//! Atomic units throughout, as everywhere else: energies in Hartree, entropy in
//! Hartree per Kelvin. Entropy in Hartree per Kelvin is an unfamiliar quantity
//! to read, and converting it for a human is the report renderer's job — one
//! multiplication by a constant that already exists, rather than a second set of
//! numbers on the result that could disagree with the first.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U, JOULES_PER_HARTREE,
    KILOGRAMS_PER_ELECTRON_MASS, METRES_PER_BOHR, STANDARD_PRESSURE_PASCAL,
    STANDARD_TEMPERATURE_KELVIN, WAVENUMBERS_PER_HARTREE,
};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_mol::symmetry::MolecularGroup;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

pub mod rotor;
pub mod scaling;
pub mod solvation;

/// Wavenumber below which a mode's harmonic entropy stops being trustworthy, in
/// cm⁻¹.
///
/// The conventional cutoff, and the one quasi-RRHO schemes damp around. It is
/// not a cliff — the harmonic entropy is already visibly too large somewhat
/// above it and merely absurd well below — so this is where a warning starts
/// rather than where the approximation fails.
pub const LOW_FREQUENCY_WARNING: f64 = 100.0;

/// How the vibrational entropy of a soft mode is treated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntropyModel {
    /// Every mode as a harmonic oscillator.
    ///
    /// The defensible baseline, and wrong for a soft mode in a specific way:
    /// `S_vib → −k ln(hν/kT)` as the frequency goes to zero, so a torsion at
    /// 10 cm⁻¹ contributes an entropy that is large, growing without bound, and
    /// confidently reported.
    Harmonic,
    /// Grimme's quasi-RRHO: interpolate toward a free rotor below the cutoff.
    ///
    /// A soft vibration in a real molecule is usually a hindered internal
    /// rotation rather than an oscillation, and a free rotor's entropy is finite
    /// where a harmonic oscillator's is not. This replaces one with the other
    /// through a damping function, leaving stiff modes essentially untouched.
    ///
    /// Empirical: the cutoff, the exponent and the averaging moment are fitted
    /// constants from one paper. That is why it is not the default — see
    /// [`EntropyModel::default`].
    QuasiRrho,
}

impl Default for EntropyModel {
    /// [`EntropyModel::Harmonic`].
    ///
    /// Not because it is better — for a floppy molecule it plainly is not — but
    /// because quasi-RRHO's three constants are values recalled from a paper
    /// rather than derived, and this workspace does not put an unverifiable
    /// number on a default path. The same rule keeps a Toffoli count refused
    /// and a license text unwritten.
    ///
    /// The `THERMO_LOW_FREQUENCY` warning names this setting when it fires, so
    /// the better model is one field away exactly when it is the one that
    /// matters. Keeping harmonic as the default also leaves every run id issued
    /// before quasi-RRHO existed unchanged.
    fn default() -> Self {
        Self::Harmonic
    }
}

/// How a soft mode's vibrational *energy* (and so the enthalpy) is treated.
///
/// Grimme's quasi-RRHO ([`EntropyModel::QuasiRrho`]) repairs the entropy
/// only. The energy has its own, smaller, failure: a harmonic oscillator's
/// thermal energy tends to `kT` as its frequency goes to zero, but a mode
/// that is really a free internal rotation (or a frustrated translation of
/// an adsorbate) carries `kT/2`. Li, Gomes, Sharada, Bell and Head-Gordon
/// (J. Phys. Chem. C 119, 1840 (2015), eq 4) interpolate the energy with the
/// same Chai–Head-Gordon damping weight, which is what Q-Chem's qRRHO and
/// GoodVibes `--qh` pair with Grimme's entropy. It is selected independently
/// of the entropy model so either can be used alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnthalpyModel {
    /// Every mode's energy as a harmonic oscillator, including its zero-point
    /// level. The default, and bit-identical to every result before this
    /// option existed.
    #[default]
    Harmonic,
    /// Li et al. eq 4, the form that paper adopts:
    /// `E_i = w(ν_i) (½hν_i + hν_i/(e^{hν_i/kT} − 1)) + (1 − w(ν_i)) kT/2`.
    ///
    /// The zero-point level is damped too, so the 0 K limit of the thermal
    /// energy is not the reported [`Thermochemistry::zero_point_energy`] when
    /// soft modes are present; the paper accepts that as "the more physical
    /// expression", and Q-Chem's qRRHO puts the zero-point term inside the
    /// weighted bracket in the same way.
    HeadGordon,
    /// Li et al. eq 14, the variant the paper discusses and does not adopt:
    /// the zero-point level `½hν_i` stays undamped and only the thermal
    /// excitation is interpolated toward `kT/2`.
    HeadGordonUndampedZpe,
}

/// Exponent of Grimme's damping function, shared with the Li et al.
/// enthalpy interpolation (their eq 5 uses the same fourth power) and with
/// [`crate::vibrations::uncertainty`], whose derivatives must match it.
pub(crate) const DAMPING_EXPONENT: i32 = 4;

/// Grimme's averaging moment of inertia, `1×10⁻⁴⁴ kg·m²`.
///
/// Caps the free rotor as the frequency goes to zero. Without it the equivalent
/// moment `μ = 1/(2ω)` diverges and takes the free-rotor entropy with it — more
/// slowly than the harmonic one, but still without bound. With it the entropy of
/// an infinitely soft mode is a constant, `10.98 cal/(mol·K)` at 298 K.
///
/// Stated in SI because that is how it is published, and converted here so the
/// conversion is visible rather than folded into a number nobody can check.
pub(crate) const AVERAGING_MOMENT_SI: f64 = 1e-44;

/// Everything that decides a thermochemical correction, given a structure and
/// its frequencies.
///
/// Temperature and pressure are conditions in the ordinary sense; the entropy
/// model is a modelling choice rather than a condition, and it lives here
/// because these choices travel together everywhere — through the job spec, the run
/// id, and the result — and splitting them would mean threading two values
/// through every signature to preserve a distinction nothing acts on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Conditions {
    /// Inherited positive frequency multiplier for vibrational thermal terms,
    /// including quasi-RRHO damping, and ZPE unless individually overridden. Does not change the
    /// electronic Hessian, raw frequencies or normal-mode vectors.
    pub frequency_scale: f64,
    /// Independent positive ZPE multiplier on RAW positive frequencies, not
    /// compounded with `frequency_scale`. `None` inherits `frequency_scale`.
    /// Changes ZPE and its additive contribution to U/H/G, never entropy.
    pub zpe_scale: Option<f64>,
    /// Independent frequency multiplier for thermal vibrational energy above
    /// ZPE, applied to RAW positive modes. `None` inherits `frequency_scale`.
    /// Does not multiply the energy itself or change entropy or ZPE.
    pub thermal_scale: Option<f64>,
    /// Independent frequency multiplier for vibrational entropy, quasi-RRHO
    /// damping and low-frequency diagnostics, applied to RAW positive modes.
    /// `None` inherits `frequency_scale`. Does not change internal energy or ZPE.
    pub entropy_scale: Option<f64>,
    /// Temperature in Kelvin.
    pub temperature: f64,
    /// Pressure in Pascals.
    pub pressure: f64,
    /// How a soft mode's vibrational entropy is treated.
    pub entropy_model: EntropyModel,
    /// How a soft mode's vibrational energy (and so the enthalpy) is treated.
    /// The damping weight is evaluated at the thermal-population frequency
    /// (`thermal_scale`, else `frequency_scale`).
    pub enthalpy_model: EnthalpyModel,
}

impl Default for Conditions {
    fn default() -> Self {
        Self {
            frequency_scale: 1.0,
            zpe_scale: None,
            thermal_scale: None,
            entropy_scale: None,
            temperature: STANDARD_TEMPERATURE_KELVIN,
            pressure: STANDARD_PRESSURE_PASCAL,
            entropy_model: EntropyModel::default(),
            enthalpy_model: EnthalpyModel::default(),
        }
    }
}

impl Conditions {
    /// Reject conditions no partition function is defined at.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-positive or non-finite
    /// temperature, pressure or frequency scale. Absolute zero is refused rather than special
    /// cased: the translational entropy diverges there, and a caller who wants
    /// the zero-point energy alone should read it off the frequency block.
    pub fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("frequency_scale", self.frequency_scale),
            ("zpe_scale", self.zpe_scale.unwrap_or(self.frequency_scale)),
            (
                "thermal_scale",
                self.thermal_scale.unwrap_or(self.frequency_scale),
            ),
            (
                "entropy_scale",
                self.entropy_scale.unwrap_or(self.frequency_scale),
            ),
            ("temperature", self.temperature),
            ("pressure", self.pressure),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(QError::InvalidInput {
                    field: format!("thermo.{field}"),
                    message: format!("expected a positive finite value, got {value}"),
                });
            }
        }
        Ok(())
    }
}

/// How a molecule rotates, which decides the rotational partition function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// A single atom: no rotation and no vibration.
    Monatomic,
    /// All nuclei on one line: two rotational degrees of freedom, `3N − 5`
    /// vibrations.
    Linear,
    /// Three rotational degrees of freedom, `3N − 6` vibrations.
    Nonlinear,
}

impl Shape {
    /// The shape a point group implies, taken alone.
    ///
    /// Not the shape a correction is computed for. The group is detected at a
    /// strict tolerance, because a symmetry number must not be assumed, and a
    /// structure an optimizer walked onto a line is `C2v` or `Cs` there while
    /// its frequencies are those of a linear molecule. The rotor follows
    /// [`crate::project::is_linear`], the same decision the vibrational
    /// analysis counted its modes by; the group supplies the symmetry number.
    #[must_use]
    pub fn of(group: MolecularGroup) -> Self {
        match group {
            MolecularGroup::Kh => Self::Monatomic,
            MolecularGroup::CInfV | MolecularGroup::DInfH => Self::Linear,
            _ => Self::Nonlinear,
        }
    }

    /// Rotational degrees of freedom.
    #[must_use]
    pub fn rotational_freedom(self) -> usize {
        match self {
            Self::Monatomic => 0,
            Self::Linear => 2,
            Self::Nonlinear => 3,
        }
    }

    /// Expected number of vibrational modes for `atoms` nuclei.
    #[must_use]
    pub fn vibrational_modes(self, atoms: usize) -> usize {
        (3 * atoms).saturating_sub(3 + self.rotational_freedom())
    }
}

/// Entropy broken into the terms it is a sum of, all in Hartree per Kelvin.
///
/// Reported apart rather than only as a total, because when a free energy is
/// wrong it is almost always one of these and the total does not say which. The
/// vibrational term is the one that misbehaves, and seeing it dominate is the
/// signal that a low-frequency mode has taken over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entropy {
    /// Sackur–Tetrode translational entropy.
    pub translational: f64,
    /// Rigid-rotor rotational entropy. Zero for a single atom.
    pub rotational: f64,
    /// Harmonic vibrational entropy, over the real modes.
    pub vibrational: f64,
    /// `k ln g` for the spin multiplicity `g`.
    pub electronic: f64,
}

impl Entropy {
    /// Total entropy, Hartree per Kelvin.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.translational + self.rotational + self.vibrational + self.electronic
    }
}

/// A thermochemical correction to an electronic energy.
///
/// Every energy here is a **correction**, not a total: add it to the electronic
/// energy to get the thermodynamic quantity. Keeping them separate is what lets
/// a caller recompute at another temperature without redoing the chemistry, and
/// what keeps the electronic energy — which this module did not compute —
/// out of numbers it did.
#[derive(Debug, Clone)]
pub struct Thermochemistry {
    /// Conditions these were evaluated at.
    pub conditions: Conditions,
    /// Molecular shape, which fixes the rotational and vibrational counts.
    pub shape: Shape,
    /// Rotational symmetry number used. `None` for a single atom.
    pub symmetry_number: Option<u32>,
    /// Entropy model the vibrational term was computed under.
    pub entropy_model: EntropyModel,
    /// Zero-point vibrational energy, Hartree.
    pub zero_point_energy: f64,
    /// `U − E_elec`, Hartree. Includes the zero-point energy.
    pub thermal_energy: f64,
    /// `H − E_elec`, Hartree.
    pub enthalpy: f64,
    /// `G − E_elec`, Hartree.
    pub gibbs: f64,
    /// Entropy, by term, Hartree per Kelvin.
    pub entropy: Entropy,
    /// Principal moments of inertia, ascending, in `mₑ·a₀²`.
    ///
    /// Reported because they are the cross-check on [`Shape`]: a molecule the
    /// point group called linear must have a vanishing smallest moment, and one
    /// it called nonlinear must not. The two are derived independently — the
    /// group from a symmetry search, these from the mass distribution — so
    /// agreement is evidence rather than tautology.
    pub inertia: [f64; 3],
    /// Entropy-scaled wavenumbers below [`LOW_FREQUENCY_WARNING`], in cm⁻¹.
    ///
    /// Empty for most molecules. Non-empty means the entropy carries a term the
    /// harmonic approximation is not entitled to, and how far below the cutoff
    /// they sit is how bad it is.
    pub low_frequencies: Vec<f64>,
}

/// Compute the thermochemical correction.
///
/// `wavenumbers` is the list from [`crate::vibrations::run`], in cm⁻¹, with
/// imaginary modes as negative numbers — they are excluded here, which is what
/// makes a transition state's free energy the conventional one.
/// Positive modes are multiplied by `conditions.frequency_scale` for thermal
/// corrections. `conditions.zpe_scale`, when supplied, independently scales
/// raw positive modes for ZPE alone; the supplied slice is never modified.
/// `thermal_scale` and `entropy_scale` independently override the frequencies
/// used in thermal vibrational energy and entropy (including quasi-RRHO and
/// soft-mode diagnostics). These empirical choices need not describe a single
/// partition function; no thermodynamic derivative consistency is asserted.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for invalid conditions, a non-positive
/// multiplicity, or a mode count that does not match the molecule's shape, and
/// propagates cancellation, memory admission, mass lookup and eigensolver errors.
/// Returns [`QError::Numeric`] for unrepresentable scaled modes or corrections.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    group: MolecularGroup,
    wavenumbers: &[f64],
    multiplicity: u32,
    conditions: Conditions,
) -> Result<Thermochemistry> {
    evaluate(ctx, mol, group, wavenumbers, multiplicity, conditions, None)
}

/// Thermochemistry with explicit masses in u and mass-preserving rotational
/// symmetry detected at the default strict geometry tolerance. Frequencies must
/// already have been computed with these same masses.
///
/// # Errors
/// Propagates invalid masses, symmetry detection and all errors of [`run`].
pub fn run_with_masses(
    ctx: &Ctx,
    mol: &Molecule,
    wavenumbers: &[f64],
    multiplicity: u32,
    conditions: Conditions,
    masses_u: &[f64],
) -> Result<Thermochemistry> {
    ctx.check_cancelled()?;
    qemicore_mol::molecule::validate_masses(mol, masses_u)?;
    let group = qemicore_mol::symmetry::detect_with_masses(ctx, mol, masses_u)?.group;
    ctx.check_cancelled()?;
    evaluate(
        ctx,
        mol,
        group,
        wavenumbers,
        multiplicity,
        conditions,
        Some(masses_u),
    )
}

fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    group: MolecularGroup,
    wavenumbers: &[f64],
    multiplicity: u32,
    conditions: Conditions,
    requested: Option<&[f64]>,
) -> Result<Thermochemistry> {
    evaluate_rotor(
        ctx,
        mol,
        &RotationalModel {
            shape: Shape::of(group),
            number: group.rotational_symmetry_number(),
            description: format!("point group {}", group.label()),
            from_point_group: true,
        },
        wavenumbers,
        multiplicity,
        conditions,
        requested,
    )
}

struct RotationalModel {
    shape: Shape,
    number: Option<u32>,
    description: String,
    /// The shape was read off a point group, so a structure that is linear by
    /// [`crate::project::is_linear`] is taken as linear whatever the group
    /// says. An explicitly declared shape is held to instead.
    from_point_group: bool,
}

/// Internal composition after a complete isotope action/model consistency check.
/// No fictitious point group and no independently redetected scalar divisor.
pub(crate) fn run_with_stabilizer(
    ctx: &Ctx,
    mol: &Molecule,
    wavenumbers: &[f64],
    masses_u: &[f64],
    conditions: Conditions,
    shape: Shape,
    stabilizer_order: usize,
) -> Result<Thermochemistry> {
    ctx.check_cancelled()?;
    qemicore_mol::molecule::validate_masses(mol, masses_u)?;
    if stabilizer_order == 0
        || stabilizer_order > crate::proper_symmetry::MAX_GROUP_ORDER
        || (shape == Shape::Monatomic && stabilizer_order != 1)
        || (shape == Shape::Linear && stabilizer_order > 2)
    {
        return Err(QError::InvalidInput {
            field: "thermo.stabilizer".into(),
            message: "invalid complete proper stabilizer for the declared shape".into(),
        });
    }
    let number = if shape == Shape::Monatomic {
        None
    } else {
        Some(
            u32::try_from(stabilizer_order).map_err(|_| QError::InvalidInput {
                field: "thermo.stabilizer".into(),
                message: "unrepresentable stabilizer order".into(),
            })?,
        )
    };
    evaluate_rotor(
        ctx,
        mol,
        &RotationalModel {
            shape,
            number,
            description: format!("explicit proper stabilizer of order {stabilizer_order}"),
            from_point_group: false,
        },
        wavenumbers,
        mol.multiplicity,
        conditions,
        Some(masses_u),
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "one pass over the modes accumulates every vibrational term, so the default arithmetic stays in one place and bit-identical"
)]
fn evaluate_rotor(
    ctx: &Ctx,
    mol: &Molecule,
    model: &RotationalModel,
    wavenumbers: &[f64],
    multiplicity: u32,
    conditions: Conditions,
    requested: Option<&[f64]>,
) -> Result<Thermochemistry> {
    let _workspace = admit(ctx, mol, wavenumbers, multiplicity, conditions)?;
    let masses = if let Some(requested) = requested {
        qemicore_mol::molecule::masses_u(mol, Some(requested))?
            .into_iter()
            .map(|m| m * ELECTRON_MASSES_PER_U)
            .collect()
    } else {
        masses(mol)?
    };
    // Settled before the modes are counted: the count is what the shape checks.
    let shape = settle_shape(model, crate::project::is_linear(mol, &masses))?;
    check_mode_count(mol, shape, wavenumbers)?;
    let real = scaled_real_modes(ctx, wavenumbers, conditions.frequency_scale)?;

    let (t, kt) = (
        conditions.temperature,
        BOLTZMANN_HARTREE_PER_KELVIN * conditions.temperature,
    );
    let total_mass: f64 = masses.iter().sum();
    let (inertia, axis) = principal_moments(ctx, mol, &masses)?;

    let s_translational = translational_entropy(total_mass, kt, conditions.pressure);
    // A structure taken as linear against its strict group has the symmetry
    // number of the linear molecule, not the group's: see `settle_shape`.
    let symmetry_number = if shape == Shape::Linear && model.shape == Shape::Nonlinear {
        Some(linear_symmetry_number(mol, &masses, axis))
    } else {
        model.number
    };
    let s_rotational = rotational_entropy(shape, symmetry_number, inertia, t);
    let u_rotational = 0.5 * f64::from(u8::try_from(shape.rotational_freedom()).unwrap_or(3)) * kt;

    // ── vibration ────────────────────────────────────────────────────────
    // Imaginary modes are dropped, which is the convention for a transition
    // state: an imaginary frequency is not an oscillation, has no zero-point
    // level and no thermal population, and folding in its magnitude would
    // inflate every barrier's free energy by a term that does not exist.
    let mut low_frequencies = Vec::new();

    let mut zero_point_energy = 0.0;
    let mut u_vibrational = 0.0;
    let mut s_vibrational = 0.0;
    // Li et al. accumulators, touched only when that model is selected so the
    // default arithmetic is unchanged to the last bit.
    let quasi_enthalpy = conditions.enthalpy_model != EnthalpyModel::Harmonic;
    let mut damped_zero_point = 0.0;
    let mut damped_thermal = 0.0;
    for (&raw, &wavenumber) in wavenumbers.iter().filter(|w| **w > 0.0).zip(&real) {
        ctx.check_cancelled()?;
        let quantum = wavenumber / WAVENUMBERS_PER_HARTREE;
        zero_point_energy += 0.5 * quantum;
        let thermal_quantum = if let Some(scale) = conditions.thermal_scale {
            scaled_override(raw, scale, "thermal_scale")? / WAVENUMBERS_PER_HARTREE
        } else {
            quantum
        };
        let x = thermal_quantum / kt;
        // `exp_m1` rather than `exp() - 1`: at 3000 cm-1 and room temperature
        // `x` is about 14, but a very soft mode gives `x` near zero where
        // `exp(x) - 1` loses most of its significant digits to cancellation.
        let denominator = x.exp_m1();
        // The internal energy is harmonic unless the Li et al. enthalpy
        // interpolation is selected separately: Grimme's interpolation is
        // defined for the entropy alone.
        u_vibrational += thermal_quantum / denominator;
        if quasi_enthalpy {
            let weight = damping(thermal_quantum * WAVENUMBERS_PER_HARTREE);
            let zero_point = 0.5
                * conditions
                    .zpe_scale
                    .map_or(quantum, |s| raw * s / WAVENUMBERS_PER_HARTREE);
            damped_zero_point += weight * zero_point;
            damped_thermal += weight * (thermal_quantum / denominator) + (1.0 - weight) * 0.5 * kt;
        }
        let entropy_wavenumber = if let Some(scale) = conditions.entropy_scale {
            scaled_override(raw, scale, "entropy_scale")?
        } else {
            wavenumber
        };
        if entropy_wavenumber < LOW_FREQUENCY_WARNING {
            low_frequencies.push(entropy_wavenumber);
        }
        let quantum = entropy_wavenumber / WAVENUMBERS_PER_HARTREE;
        let x = quantum / kt;
        let denominator = x.exp_m1();
        let harmonic = BOLTZMANN_HARTREE_PER_KELVIN * (x / denominator - (-x).exp_m1().abs().ln());
        s_vibrational += match conditions.entropy_model {
            EntropyModel::Harmonic => harmonic,
            EntropyModel::QuasiRrho => {
                let weight = damping(entropy_wavenumber);
                weight * harmonic + (1.0 - weight) * free_rotor_entropy(quantum, kt)
            }
        };
    }

    // An independent ZPE scale is applied to RAW modes, never to the thermally
    // scaled array. Keep the ordinary accumulation above unchanged so existing
    // jobs retain their exact arithmetic. This opt-in pass allocates no array.
    if let Some(scale) = conditions.zpe_scale {
        zero_point_energy = scaled_zpe(ctx, wavenumbers, scale)?;
    }

    // ── electronic ───────────────────────────────────────────────────────
    let s_electronic = BOLTZMANN_HARTREE_PER_KELVIN * f64::from(multiplicity).ln();

    let entropy = Entropy {
        translational: s_translational,
        rotational: s_rotational,
        vibrational: s_vibrational,
        electronic: s_electronic,
    };
    // Under the Li et al. interpolation the vibrational energy is replaced as a
    // whole; eq 4 also damps the zero-point level, eq 14 keeps it.
    let (zero_point_in_energy, u_vibrational) = match conditions.enthalpy_model {
        EnthalpyModel::Harmonic => (zero_point_energy, u_vibrational),
        EnthalpyModel::HeadGordon => (damped_zero_point, damped_thermal),
        EnthalpyModel::HeadGordonUndampedZpe => (zero_point_energy, damped_thermal),
    };
    // `U = ZPE + thermal translation + rotation + vibration`. The electronic
    // term contributes no energy, only a degeneracy.
    let thermal_energy = zero_point_in_energy + 1.5 * kt + u_rotational + u_vibrational;
    // An ideal gas: `H = U + PV = U + kT`.
    let enthalpy = thermal_energy + kt;
    let gibbs = enthalpy - t * entropy.total();
    if [
        zero_point_energy,
        thermal_energy,
        enthalpy,
        gibbs,
        entropy.total(),
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(QError::Numeric {
            operation: "thermo".into(),
            message: "non-finite thermochemical correction; check conditions and frequency scale"
                .into(),
        });
    }

    Ok(Thermochemistry {
        conditions,
        shape,
        symmetry_number,
        entropy_model: conditions.entropy_model,
        zero_point_energy,
        thermal_energy,
        enthalpy,
        gibbs,
        entropy,
        inertia,
        low_frequencies,
    })
}

/// The shape the correction is computed for, from what the symmetry declares
/// and whether the structure is linear by [`crate::project::is_linear`].
///
/// The two agree for every structure that is on its line or well off it. Where
/// they do not, the structure is within an optimizer's residue of a line while
/// its strict point group is a bent one, and it is a linear molecule: the
/// vibrational analysis gave it `3N − 5` frequencies by the same test, and a
/// three-axis rotor about a moment that small has no classical partition
/// function. Its symmetry number is then the linear molecule's, from
/// [`linear_symmetry_number`], and not the strict group's: with atoms a
/// tolerance or two off the axis the detector reports rotations about that
/// axis that every such structure passes — `C3h` for a triatomic — and their
/// order is not a symmetry number of anything.
///
/// Anything else is two parts of this code contradicting each other.
fn settle_shape(model: &RotationalModel, linear: bool) -> Result<Shape> {
    match (model.shape, linear) {
        (Shape::Monatomic, _) => Ok(Shape::Monatomic),
        (Shape::Linear, true) => Ok(Shape::Linear),
        (Shape::Nonlinear, false) => Ok(Shape::Nonlinear),
        (Shape::Nonlinear, true) if model.from_point_group => Ok(Shape::Linear),
        (shape, _) => Err(QError::Internal {
            location: "qemicore-opt/thermo".into(),
            message: format!(
                "the {} implies a {shape:?} molecule, but its moments of inertia make it {}",
                model.description,
                if linear { "linear" } else { "nonlinear" }
            ),
        }),
    }
}

/// The symmetry number of the linear molecule a nearly linear structure is: 2
/// when turning it end over end maps it onto itself, 1 otherwise.
///
/// Decided along the axis, at the strict symmetry tolerance, between atoms of
/// one element and one mass: each atom at `t` from the centre of mass needs a
/// partner at `−t`. The distances off the axis are the residue the structure is
/// linear in spite of and take no part; the positions along it are the
/// molecule, and two bonds that differ by more than the strict tolerance are
/// two different bonds here exactly as they are to the point group.
fn linear_symmetry_number(mol: &Molecule, masses: &[f64], axis: [f64; 3]) -> u32 {
    let project = |atom: &qemicore_mol::Atom| {
        atom.position.x * axis[0] + atom.position.y * axis[1] + atom.position.z * axis[2]
    };
    let total: f64 = masses.iter().sum();
    let mut centre = 0.0;
    for (atom, m) in mol.atoms.iter().zip(masses) {
        centre += m * project(atom) / total;
    }
    let along: Vec<f64> = mol
        .atoms
        .iter()
        .map(|atom| project(atom) - centre)
        .collect();
    let tolerance = qemicore_mol::symmetry::DEFAULT_TOLERANCE;
    let mut taken = vec![false; along.len()];
    for i in 0..along.len() {
        if taken[i] {
            continue;
        }
        // An atom at the centre is its own partner.
        let partner = (i..along.len()).find(|&j| {
            !taken[j]
                && mol.atoms[j].z == mol.atoms[i].z
                && masses[j].to_bits() == masses[i].to_bits()
                && (along[i] + along[j]).abs() <= tolerance
        });
        match partner {
            Some(j) => {
                taken[i] = true;
                taken[j] = true;
            }
            None => return 1,
        }
    }
    2
}

/// Independently scale validated raw modes; final sum validation is in evaluate.
fn scaled_override(raw: f64, scale: f64, field: &str) -> Result<f64> {
    let scaled = raw * scale;
    let quantum = scaled / WAVENUMBERS_PER_HARTREE;
    if !quantum.is_finite() || quantum <= 0.0 {
        return Err(QError::Numeric {
            operation: format!("thermo.{field}"),
            message: "frequency scaling overflowed or underflowed a positive mode".into(),
        });
    }
    Ok(scaled)
}

/// Independently scale validated raw modes; final sum validation is in evaluate.
fn scaled_zpe(ctx: &Ctx, wavenumbers: &[f64], scale: f64) -> Result<f64> {
    let mut zpe = 0.0;
    for &w in wavenumbers.iter().filter(|w| **w > 0.0) {
        ctx.check_cancelled()?;
        let contribution = 0.5 * ((w * scale) / WAVENUMBERS_PER_HARTREE);
        if !contribution.is_finite() || contribution <= 0.0 {
            return Err(QError::Numeric {
                operation: "thermo.zpe".into(),
                message: "ZPE scaling overflowed or underflowed a positive mode".into(),
            });
        }
        zpe += contribution;
    }
    Ok(zpe)
}

/// Validate settings, then reserve a conservative linear workspace. The mode
/// count is checked by [`check_mode_count`] once the shape is settled, which
/// needs the masses this reservation covers.
fn admit<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    wavenumbers: &[f64],
    multiplicity: u32,
    conditions: Conditions,
) -> Result<Reservation<'a>> {
    ctx.check_cancelled()?;
    conditions.validate()?;
    if multiplicity == 0 {
        return Err(QError::InvalidInput {
            field: "thermo.multiplicity".into(),
            message:
                "the electronic partition function is the spin multiplicity, which is at least one"
                    .into(),
        });
    }
    Reservation::new(ctx, workspace_bytes(mol.len(), wavenumbers.len())?)
}

/// The frequencies must be those of a molecule of this shape.
fn check_mode_count(mol: &Molecule, shape: Shape, wavenumbers: &[f64]) -> Result<()> {
    let expected = shape.vibrational_modes(mol.atoms.len());
    if wavenumbers.len() != expected {
        return Err(QError::InvalidInput {
            field: "thermo.wavenumbers".into(),
            message: format!(
                "a {shape:?} molecule of {} atoms has {expected} vibrational modes, got {}",
                mol.atoms.len(),
                wavenumbers.len()
            ),
        });
    }
    Ok(())
}

/// Native thermochemical vector/output peak; excludes isotope symmetry detection.
/// Callers using [`run_with_masses`] also need the mass-symmetry workspace.
/// This is a storage quote, not validation of a molecular shape or mode count.
///
/// # Errors
/// Refuses unrepresentable workspace sizes.
pub fn workspace_bytes(atoms: usize, modes: usize) -> Result<u64> {
    // Masses, real modes, and geometric growth of the low-frequency diagnostics.
    (atoms as u64)
        .checked_mul(8)
        .and_then(|v| {
            (modes as u64)
                .checked_mul(24)
                .and_then(|m| v.checked_add(m))
        })
        .and_then(|v| v.checked_add(4096))
        .filter(|bytes| isize::try_from(*bytes).is_ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "thermo".into(),
            message: "workspace size overflow".into(),
        })
}

/// Validate before excluding imaginary/zero modes; never silently drop NaN.
fn scaled_real_modes(ctx: &Ctx, wavenumbers: &[f64], scale: f64) -> Result<Vec<f64>> {
    let mut real = Vec::with_capacity(wavenumbers.len());
    for &w in wavenumbers {
        ctx.check_cancelled()?;
        if !w.is_finite() {
            return Err(QError::InvalidInput {
                field: "thermo.wavenumbers".into(),
                message: "all input wavenumbers must be finite".into(),
            });
        }
        if w > 0.0 {
            let scaled = w * scale;
            let quantum = scaled / WAVENUMBERS_PER_HARTREE;
            if !quantum.is_finite() || quantum <= 0.0 {
                return Err(QError::Numeric {
                    operation: "thermo".into(),
                    message: "frequency scaling overflowed or underflowed a positive mode".into(),
                });
            }
            real.push(scaled);
        }
    }
    Ok(real)
}

/// Grimme's damping function: the weight given to the harmonic treatment.
///
/// `w(ν) = 1 / (1 + (ν₀/ν)⁴)` with `ν₀` the low-frequency cutoff. It is a half
/// at the cutoff exactly, near zero well below it, and near one well above —
/// which is what makes quasi-RRHO leave a stiff molecule alone.
///
/// "Near one" and not one: at 1000 cm⁻¹ the weight is `0.9999`, so a
/// quasi-RRHO entropy differs from a harmonic one in the fourth digit even for
/// a molecule with no soft mode at all. That is why the model is part of a
/// job's identity rather than a display option.
fn damping(wavenumber: f64) -> f64 {
    1.0 / (1.0 + (LOW_FREQUENCY_WARNING / wavenumber).powi(DAMPING_EXPONENT))
}

/// Entropy of a one-dimensional free rotor equivalent to this mode, Hartree per
/// Kelvin.
///
/// The equivalent moment is `μ = ħ/(2ω)`, which in atomic units is `1/(2ħω)`
/// with `ħω` the mode's energy quantum. It is then averaged against
/// [`AVERAGING_MOMENT_SI`] so that an infinitely soft mode gives a finite
/// entropy rather than a slowly diverging one:
///
/// ```text
/// μ' = μ B / (μ + B),   S_R = k [ ½ + ½ ln(2π μ' kT) ]
/// ```
fn free_rotor_entropy(quantum: f64, kt: f64) -> f64 {
    let averaging =
        AVERAGING_MOMENT_SI / (KILOGRAMS_PER_ELECTRON_MASS * METRES_PER_BOHR * METRES_PER_BOHR);
    let moment = 1.0 / (2.0 * quantum);
    let effective = moment * averaging / (moment + averaging);
    BOLTZMANN_HARTREE_PER_KELVIN * (0.5 + 0.5 * (std::f64::consts::TAU * effective * kt).ln())
}

/// Sackur–Tetrode translational entropy, Hartree per Kelvin.
///
/// `V = kT/P` is the volume per molecule of an ideal gas, which is what makes
/// this a *standard-state* entropy rather than a property of the molecule alone
/// — and why the pressure is an input rather than a constant.
fn translational_entropy(mass: f64, kt: f64, pressure: f64) -> f64 {
    let volume = kt / atomic_pressure(pressure);
    let q = (mass * kt / std::f64::consts::TAU).powf(1.5) * volume;
    BOLTZMANN_HARTREE_PER_KELVIN * (q.ln() + 2.5)
}

/// Rigid-rotor rotational entropy, Hartree per Kelvin.
///
/// The symmetry number divides the partition function, so it subtracts
/// `k ln σ` from the entropy. That is the whole reason the full point group had
/// to be built: `σ` is 12 for methane and 4 for the abelian subgroup an SCF can
/// use, and the difference is `R ln 3` with no other symptom.
fn rotational_entropy(
    shape: Shape,
    symmetry_number: Option<u32>,
    inertia: [f64; 3],
    temperature: f64,
) -> f64 {
    let Some(sigma) = symmetry_number else {
        return 0.0;
    };
    match shape {
        Shape::Monatomic => 0.0,
        Shape::Linear => {
            // The unique non-zero moment. For a linear molecule two of the
            // three are equal and the third is zero, so the largest is the one.
            let theta = rotational_temperature(inertia[2]);
            let q = temperature / (f64::from(sigma) * theta);
            BOLTZMANN_HARTREE_PER_KELVIN * (q.ln() + 1.0)
        }
        Shape::Nonlinear => {
            let product: f64 = inertia.iter().map(|i| rotational_temperature(*i)).product();
            let q = std::f64::consts::PI.sqrt() / f64::from(sigma)
                * (temperature * temperature * temperature / product).sqrt();
            BOLTZMANN_HARTREE_PER_KELVIN * (q.ln() + 1.5)
        }
    }
}

/// Atomic masses in electron masses, one per atom.
fn masses(mol: &Molecule) -> Result<Vec<f64>> {
    mol.atoms
        .iter()
        .map(|a| Ok(qemicore_mol::element::mass(a.z)? * ELECTRON_MASSES_PER_U))
        .collect()
}

/// Pressure in Hartree per Bohr³, from Pascals.
///
/// Derived from the two base constants rather than tabulated, so the recalled
/// quantities are `E_h` in Joules and `a₀` in metres — both famous — instead of
/// one obscure product. A test pins the result against the published
/// `2.9421×10¹³ Pa` per atomic unit.
fn atomic_pressure(pascals: f64) -> f64 {
    let pascals_per_atomic = JOULES_PER_HARTREE / METRES_PER_BOHR.powi(3);
    pascals / pascals_per_atomic
}

/// Characteristic rotational temperature `Θ = ħ²/(2 I k)`, in Kelvin.
///
/// `ħ = 1` in atomic units, so this is `1/(2 I k)` with `I` in `mₑ·a₀²`.
fn rotational_temperature(moment: f64) -> f64 {
    1.0 / (2.0 * moment * BOLTZMANN_HARTREE_PER_KELVIN)
}

/// Principal moments of inertia about the centre of mass, ascending.
/// The principal moments, ascending, and the axis of the smallest: the
/// molecular axis of a linear structure.
fn principal_moments(ctx: &Ctx, mol: &Molecule, masses: &[f64]) -> Result<([f64; 3], [f64; 3])> {
    let total: f64 = masses.iter().sum();
    let mut centre = [0.0; 3];
    for (atom, m) in mol.atoms.iter().zip(masses) {
        centre[0] += m * atom.position.x / total;
        centre[1] += m * atom.position.y / total;
        centre[2] += m * atom.position.z / total;
    }

    let mut tensor = Matrix::zeros(3, 3);
    for (atom, m) in mol.atoms.iter().zip(masses) {
        let r = [
            atom.position.x - centre[0],
            atom.position.y - centre[1],
            atom.position.z - centre[2],
        ];
        let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for i in 0..3 {
            for j in 0..3 {
                let identity = f64::from(u8::from(i == j));
                tensor.set(i, j, tensor.get(i, j) + m * (r2 * identity - r[i] * r[j]));
            }
        }
    }
    let (values, vectors) = eigh(ctx, &tensor)?;
    Ok((
        [values[0], values[1], values[2]],
        [vectors.get(0, 0), vectors.get(1, 0), vectors.get(2, 0)],
    ))
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    #[test]
    fn shared_thermo_workspace_quote_preserves_native_vector_price() {
        for (atoms, modes) in [(1, 0), (2, 1), (3, 3), (128, 378)] {
            assert_eq!(
                workspace_bytes(atoms, modes).unwrap(),
                atoms as u64 * 8 + modes as u64 * 24 + 4096
            );
        }
        assert!(workspace_bytes(usize::MAX, 0).is_err());
        assert!(workspace_bytes(0, usize::MAX).is_err());
    }

    fn argon() -> Molecule {
        Molecule::new(
            vec![Atom::new("Ar", Point::bohr(0.0, 0.0, 0.0)).expect("Ar")],
            0,
            1,
        )
        .expect("argon")
    }

    /// Water at its RHF/STO-3G minimum, with the frequencies this engine
    /// computes there.
    fn water() -> (Molecule, Vec<f64>) {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.017_886)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.432_468, 1.219_368)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.432_468, 1.219_368)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        (mol, vec![2170.0, 4140.0, 4391.1])
    }

    #[test]
    fn explicit_isotope_masses_reach_translation_rotation_and_symmetry() {
        let ctx = Ctx::new();
        let (mol, frequencies) = water();
        let masses = qemicore_mol::molecule::masses_u(&mol, None).unwrap();
        let plain = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &frequencies,
            1,
            Conditions::default(),
        )
        .unwrap();
        let default =
            run_with_masses(&ctx, &mol, &frequencies, 1, Conditions::default(), &masses).unwrap();
        assert_eq!(format!("{plain:?}"), format!("{default:?}"));
        let heavy: Vec<_> = masses.iter().map(|m| 2.0 * m).collect();
        let scaled =
            run_with_masses(&ctx, &mol, &frequencies, 1, Conditions::default(), &heavy).unwrap();
        let shift = 1.5 * BOLTZMANN_HARTREE_PER_KELVIN * 2.0_f64.ln();
        assert!((scaled.entropy.translational - plain.entropy.translational - shift).abs() < 1e-16);
        assert!((scaled.entropy.rotational - plain.entropy.rotational - shift).abs() < 1e-16);
        assert_eq!(scaled.symmetry_number, Some(2));
        let labeled = run_with_masses(
            &ctx,
            &mol,
            &frequencies,
            1,
            Conditions::default(),
            &[masses[0], masses[1], 2.0 * masses[2]],
        )
        .unwrap();
        assert_eq!(labeled.symmetry_number, Some(1));
        let wrong_group = evaluate(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &frequencies,
            1,
            Conditions::default(),
            Some(&[masses[0], masses[1], 2.0 * masses[2]]),
        )
        .unwrap();
        assert!(
            (labeled.entropy.rotational
                - wrong_group.entropy.rotational
                - BOLTZMANN_HARTREE_PER_KELVIN * 2.0_f64.ln())
            .abs()
                < 1e-16
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn independent_thermal_and_entropy_scales_match_separate_uniform_references() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let raw = [-500.0, 150.0, 3000.0];
        for entropy_model in [EntropyModel::Harmonic, EntropyModel::QuasiRrho] {
            for temperature in [200.0, 400.0] {
                let conditions = Conditions {
                    frequency_scale: 0.8,
                    entropy_model,
                    temperature,
                    ..Conditions::default()
                };
                let evaluate = |c| run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, c).unwrap();
                let base = evaluate(conditions);
                let energy = evaluate(Conditions {
                    frequency_scale: 0.6,
                    ..conditions
                });
                let entropy = evaluate(Conditions {
                    frequency_scale: 0.3,
                    ..conditions
                });
                let zpe = evaluate(Conditions {
                    frequency_scale: 0.9,
                    ..conditions
                });
                let independent = evaluate(Conditions {
                    thermal_scale: Some(0.6),
                    entropy_scale: Some(0.3),
                    zpe_scale: Some(0.9),
                    ..conditions
                });
                assert_eq!(independent.zero_point_energy, zpe.zero_point_energy);
                assert_eq!(independent.entropy, entropy.entropy);
                assert_eq!(independent.low_frequencies, vec![45.0]);
                assert_eq!(independent.inertia, base.inertia);
                let expected_u =
                    energy.thermal_energy - energy.zero_point_energy + zpe.zero_point_energy;
                assert!((independent.thermal_energy - expected_u).abs() < 1e-16);
                assert!(
                    (independent.enthalpy
                        - expected_u
                        - BOLTZMANN_HARTREE_PER_KELVIN * temperature)
                        .abs()
                        < 1e-16
                );
                assert_eq!(
                    independent.gibbs,
                    independent.enthalpy - temperature * entropy.entropy.total()
                );
                let redundant = evaluate(Conditions {
                    thermal_scale: Some(0.8),
                    entropy_scale: Some(0.8),
                    ..conditions
                });
                assert_eq!(redundant.thermal_energy, base.thermal_energy);
                assert_eq!(redundant.entropy, base.entropy);
                assert_eq!(redundant.gibbs, base.gibbs);
                assert_eq!(redundant.low_frequencies, base.low_frequencies);
            }
        }
        assert_eq!(raw, [-500.0, 150.0, 3000.0]);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn independent_thermal_populations_and_entropy_match_si_arithmetic() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let raw = [-500.0, 0.0, 150.0];
        let conditions = Conditions {
            frequency_scale: 0.8,
            zpe_scale: Some(0.9),
            thermal_scale: Some(0.6),
            entropy_scale: Some(0.3),
            temperature: 350.0,
            ..Conditions::default()
        };
        let result = run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, conditions).unwrap();
        let kt = 1.380_649e-23 * 350.0;
        let quantum = |scale: f64| 6.626_070_15e-34 * 299_792_458.0 * 100.0 * 150.0 * scale;
        let zpe = 0.5 * quantum(0.9);
        let thermal = quantum(0.6) / (quantum(0.6) / kt).exp_m1();
        // Nonlinear rotation and translation each contribute 3 kT / 2.
        let expected_u = (zpe + 3.0 * kt + thermal) / JOULES_PER_HARTREE;
        let x = quantum(0.3) / kt;
        let expected_s =
            1.380_649e-23 * (x / x.exp_m1() - (1.0 - (-x).exp()).ln()) / JOULES_PER_HARTREE;
        assert!((result.thermal_energy - expected_u).abs() < 1e-12);
        assert!((result.entropy.vibrational - expected_s).abs() < 1e-14);
        assert_eq!(result.low_frequencies, vec![45.0]);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn independent_thermal_scales_leave_atom_limits_unchanged() {
        let ctx = Ctx::new();
        let base = run(
            &ctx,
            &argon(),
            MolecularGroup::Kh,
            &[],
            1,
            Conditions::default(),
        )
        .unwrap();
        let scaled = run(
            &ctx,
            &argon(),
            MolecularGroup::Kh,
            &[],
            1,
            Conditions {
                frequency_scale: 0.8,
                zpe_scale: Some(0.9),
                thermal_scale: Some(0.6),
                entropy_scale: Some(0.3),
                ..Conditions::default()
            },
        )
        .unwrap();
        assert_eq!(scaled.zero_point_energy, 0.0);
        assert_eq!(scaled.thermal_energy, base.thermal_energy);
        assert_eq!(scaled.enthalpy, base.enthalpy);
        assert_eq!(scaled.entropy, base.entropy);
        assert_eq!(scaled.gibbs, base.gibbs);
        assert!(scaled.low_frequencies.is_empty());
    }

    #[test]
    fn independent_thermal_scales_refuse_invalid_arithmetic_and_honor_context() {
        let ctx = Ctx::new();
        let (mol, raw) = water();
        for field in ["thermal_scale", "entropy_scale"] {
            for scale in [
                0.0,
                -1.0,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::MAX,
                f64::from_bits(1),
            ] {
                let mut conditions = Conditions::default();
                if field == "thermal_scale" {
                    conditions.thermal_scale = Some(scale);
                } else {
                    conditions.entropy_scale = Some(scale);
                }
                let err = run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, conditions).unwrap_err();
                if scale.is_finite() && scale > 0.0 {
                    assert!(
                        matches!(err, QError::Numeric { operation, .. } if operation == format!("thermo.{field}"))
                    );
                } else {
                    assert!(
                        matches!(err, QError::InvalidInput { field: name, .. } if name == format!("thermo.{field}"))
                    );
                }
                assert_eq!(ctx.memory().used(), 0);
            }
        }
        let conditions = Conditions {
            thermal_scale: Some(0.6),
            entropy_scale: Some(0.3),
            ..Conditions::default()
        };
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            run(
                &cancelled,
                &mol,
                MolecularGroup::Cnv(2),
                &raw,
                1,
                conditions
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(cancelled.memory().used(), 0);
        let large = Molecule::new(
            (0..20_000)
                .map(|i| Atom::new("He", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
                .collect(),
            0,
            1,
        )
        .unwrap();
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            run(
                &tiny,
                &large,
                MolecularGroup::DInfH,
                &vec![100.0; 59_995],
                1,
                conditions
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
    }

    #[test]
    fn independent_zpe_scale_changes_only_the_additive_energy_for_both_models() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let raw = [-500.0, 150.0, 3000.0];
        for entropy_model in [EntropyModel::Harmonic, EntropyModel::QuasiRrho] {
            let conditions = Conditions {
                frequency_scale: 0.5,
                entropy_model,
                ..Conditions::default()
            };
            let base = run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, conditions).unwrap();
            for scale in [0.5, 0.7, 1.0, 1.2] {
                let result = run(
                    &ctx,
                    &mol,
                    MolecularGroup::Cnv(2),
                    &raw,
                    1,
                    Conditions {
                        zpe_scale: Some(scale),
                        ..conditions
                    },
                )
                .unwrap();
                // Independent SI h*c*sum(wavenumbers)/2, converting cm^-1 to m^-1.
                // This catches both a unit error and accidental multiplication
                // by frequency_scale a second time.
                let expected =
                    0.5 * 6.626_070_15e-34 * 299_792_458.0 * 100.0 * (150.0 + 3000.0) * scale
                        / JOULES_PER_HARTREE;
                assert!((result.zero_point_energy - expected).abs() < 1e-12);
                let shift = result.zero_point_energy - base.zero_point_energy;
                for (after, before) in [
                    (result.thermal_energy, base.thermal_energy),
                    (result.enthalpy, base.enthalpy),
                    (result.gibbs, base.gibbs),
                ] {
                    assert!((after - before - shift).abs() < 1e-16);
                }
                assert_eq!(result.entropy, base.entropy);
                assert_eq!(result.low_frequencies, vec![75.0]);
                assert_eq!(result.inertia, base.inertia);
                assert_eq!(result.symmetry_number, base.symmetry_number);
                if scale == conditions.frequency_scale {
                    assert_eq!(result.zero_point_energy, base.zero_point_energy);
                    assert_eq!(result.gibbs, base.gibbs);
                }
            }
        }
        assert_eq!(raw, [-500.0, 150.0, 3000.0]);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn fixed_zpe_scale_is_independent_of_thermal_scaling_and_temperature() {
        let ctx = Ctx::new();
        let (mol, raw) = water();
        let mut zpe = None;
        let mut entropies = Vec::new();
        for (frequency_scale, temperature) in [(0.5, 200.0), (1.2, 400.0)] {
            let result = run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &raw,
                1,
                Conditions {
                    frequency_scale,
                    temperature,
                    zpe_scale: Some(0.9),
                    ..Conditions::default()
                },
            )
            .unwrap();
            if let Some(expected) = zpe {
                assert_eq!(result.zero_point_energy, expected);
            }
            zpe = Some(result.zero_point_energy);
            entropies.push(result.entropy.vibrational);
        }
        assert_ne!(entropies[0], entropies[1]);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn independent_zpe_excludes_nonpositive_modes_and_leaves_atoms_unchanged() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let settings = Conditions {
            zpe_scale: Some(0.7),
            ..Conditions::default()
        };
        let result = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[-500.0, 0.0, 1000.0],
            1,
            settings,
        )
        .unwrap();
        assert_eq!(result.zero_point_energy, 350.0 / WAVENUMBERS_PER_HARTREE);
        let base = run(
            &ctx,
            &argon(),
            MolecularGroup::Kh,
            &[],
            1,
            Conditions::default(),
        )
        .unwrap();
        let scaled = run(&ctx, &argon(), MolecularGroup::Kh, &[], 1, settings).unwrap();
        assert_eq!(scaled.zero_point_energy, 0.0);
        assert_eq!(scaled.thermal_energy, base.thermal_energy);
        assert_eq!(scaled.enthalpy, base.enthalpy);
        assert_eq!(scaled.gibbs, base.gibbs);
        assert_eq!(scaled.entropy, base.entropy);
    }

    #[test]
    fn independent_zpe_refuses_invalid_arithmetic_and_honors_context() {
        let ctx = Ctx::new();
        let (mol, raw) = water();
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &raw,
                1,
                Conditions {
                    zpe_scale: Some(scale),
                    ..Conditions::default()
                },
            )
            .unwrap_err();
            assert!(
                matches!(err, QError::InvalidInput { field, .. } if field == "thermo.zpe_scale")
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        for scale in [f64::MAX, f64::from_bits(1)] {
            let err = run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &raw,
                1,
                Conditions {
                    zpe_scale: Some(scale),
                    ..Conditions::default()
                },
            )
            .unwrap_err();
            assert_eq!(err.code(), "NUMERIC");
            assert_eq!(ctx.memory().used(), 0);
        }
        let settings = Conditions {
            zpe_scale: Some(0.9),
            ..Conditions::default()
        };
        let atoms = (0..20_000)
            .map(|i| Atom::new("He", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
            .collect();
        let large = Molecule::new(atoms, 0, 1).unwrap();
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            run(
                &tiny,
                &large,
                MolecularGroup::DInfH,
                &vec![100.0; 59_995],
                1,
                settings
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, settings)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn frequency_scaling_matches_prescaled_inputs_for_both_entropy_models() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let raw = [-500.0, 150.0, 3000.0];
        for entropy_model in [EntropyModel::Harmonic, EntropyModel::QuasiRrho] {
            for scale in [0.5, 1.0, 1.2] {
                let conditions = Conditions {
                    entropy_model,
                    ..Conditions::default()
                };
                let baseline =
                    run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, conditions).unwrap();
                let scaled = run(
                    &ctx,
                    &mol,
                    MolecularGroup::Cnv(2),
                    &raw,
                    1,
                    Conditions {
                        frequency_scale: scale,
                        ..conditions
                    },
                )
                .unwrap();
                let prepared = raw.map(|w| w * scale);
                let expected =
                    run(&ctx, &mol, MolecularGroup::Cnv(2), &prepared, 1, conditions).unwrap();
                assert_eq!(scaled.zero_point_energy, expected.zero_point_energy);
                assert_eq!(scaled.thermal_energy, expected.thermal_energy);
                assert_eq!(scaled.enthalpy, expected.enthalpy);
                assert_eq!(scaled.gibbs, expected.gibbs);
                assert_eq!(scaled.entropy, expected.entropy);
                assert_eq!(scaled.low_frequencies, expected.low_frequencies);
                assert_eq!(scaled.entropy.translational, baseline.entropy.translational);
                assert_eq!(scaled.entropy.rotational, baseline.entropy.rotational);
                assert_eq!(scaled.entropy.electronic, baseline.entropy.electronic);
                assert_eq!(scaled.inertia, baseline.inertia);
                assert!(
                    (scaled.zero_point_energy - scale * baseline.zero_point_energy).abs() < 1e-15
                );
                if scale < 1.0 {
                    assert_eq!(scaled.low_frequencies, vec![75.0]);
                }
            }
        }
        assert_eq!(raw, [-500.0, 150.0, 3000.0]);
    }

    #[test]
    fn scaled_oscillators_match_independent_thermal_arithmetic() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let raw = [100.0, 500.0, 1000.0];
        let conditions = Conditions {
            temperature: 400.0,
            frequency_scale: 0.8,
            ..Conditions::default()
        };
        let result = run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, conditions).unwrap();
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * conditions.temperature;
        let mut expected_zpe = 0.0;
        let mut expected_thermal = 3.0 * kt; // translation + nonlinear rotation
        let mut expected_entropy = 0.0;
        for w in raw {
            let quantum = w * 0.8 / WAVENUMBERS_PER_HARTREE;
            let x = quantum / kt;
            expected_zpe += 0.5 * quantum;
            expected_thermal += quantum / (x.exp() - 1.0);
            expected_entropy +=
                BOLTZMANN_HARTREE_PER_KELVIN * (x / (x.exp() - 1.0) - (1.0 - (-x).exp()).ln());
        }
        assert!((result.zero_point_energy - expected_zpe).abs() < 1e-15);
        assert!((result.thermal_energy - expected_zpe - expected_thermal).abs() < 1e-15);
        assert!((result.entropy.vibrational - expected_entropy).abs() < 1e-18);
        assert_eq!(result.low_frequencies, vec![80.0]);
        assert!(
            (result.gibbs - result.enthalpy + conditions.temperature * result.entropy.total())
                .abs()
                < 1e-15
        );
    }

    #[test]
    fn scaling_an_atom_changes_no_thermochemical_number() {
        let ctx = Ctx::new();
        let baseline = run(
            &ctx,
            &argon(),
            MolecularGroup::Kh,
            &[],
            1,
            Conditions::default(),
        )
        .unwrap();
        let scaled = run(
            &ctx,
            &argon(),
            MolecularGroup::Kh,
            &[],
            1,
            Conditions {
                frequency_scale: 0.8,
                ..Conditions::default()
            },
        )
        .unwrap();
        assert_eq!(scaled.zero_point_energy, 0.0);
        assert_eq!(scaled.thermal_energy, baseline.thermal_energy);
        assert_eq!(scaled.enthalpy, baseline.enthalpy);
        assert_eq!(scaled.gibbs, baseline.gibbs);
        assert_eq!(scaled.entropy, baseline.entropy);
    }

    #[test]
    fn scaling_rejects_invalid_and_unrepresentable_inputs_and_honors_context() {
        let ctx = Ctx::new();
        let (mol, raw) = water();
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                run(
                    &ctx,
                    &mol,
                    MolecularGroup::Cnv(2),
                    &raw,
                    1,
                    Conditions {
                        frequency_scale: scale,
                        ..Conditions::default()
                    }
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                run(
                    &ctx,
                    &mol,
                    MolecularGroup::Cnv(2),
                    &[invalid, 100.0, 500.0],
                    1,
                    Conditions::default()
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        for scale in [f64::MAX, f64::from_bits(1)] {
            assert_eq!(
                run(
                    &ctx,
                    &mol,
                    MolecularGroup::Cnv(2),
                    &raw,
                    1,
                    Conditions {
                        frequency_scale: scale,
                        ..Conditions::default()
                    }
                )
                .unwrap_err()
                .code(),
                "NUMERIC"
            );
        }
        let atoms = (0..20_000)
            .map(|i| Atom::new("He", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
            .collect();
        let large = Molecule::new(atoms, 0, 1).unwrap();
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            run(
                &tiny,
                &large,
                MolecularGroup::DInfH,
                &vec![100.0; 59_995],
                1,
                Conditions::default()
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &raw,
                1,
                Conditions::default()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
    }

    /// The pressure conversion, against the published value.
    ///
    /// `E_h/a₀³` is `2.9421×10¹³ Pa`. Deriving it from the two base constants
    /// rather than tabulating it means this test checks the arithmetic, and the
    /// published value checks the two constants.
    #[test]
    fn the_atomic_unit_of_pressure_is_the_published_one() {
        let pascals_per_atomic = JOULES_PER_HARTREE / METRES_PER_BOHR.powi(3);
        assert!(
            (pascals_per_atomic / 2.942_101_5e13 - 1.0).abs() < 1e-7,
            "got {pascals_per_atomic:e} Pa per atomic unit"
        );
        // And the round trip: one atmosphere back out again.
        let atmosphere = atomic_pressure(STANDARD_PRESSURE_PASCAL);
        assert!((atmosphere * pascals_per_atomic - STANDARD_PRESSURE_PASCAL).abs() < 1e-6);
    }

    /// The translational entropy of a monatomic gas, against Sackur–Tetrode
    /// evaluated **entirely in SI** in this test.
    ///
    /// The strongest check available on the unit path, and it needs no
    /// literature value: the two routes share no constant except the masses,
    /// and any error in the Boltzmann constant, the mass conversion, or the
    /// pressure conversion moves one and not the other.
    #[test]
    fn the_translational_entropy_matches_an_independent_si_calculation() {
        let ctx = Ctx::new();
        let mol = argon();
        let thermo = run(
            &ctx,
            &mol,
            MolecularGroup::Kh,
            &[],
            1,
            Conditions::default(),
        )
        .expect("thermochemistry");

        // SI, from scratch.
        let (k, h, na) = (1.380_649e-23, 6.626_070_15e-34, 6.022_140_76e23);
        let mass = qemicore_mol::element::mass(18).expect("Ar") / na / 1000.0; // kg
        let (t, p) = (STANDARD_TEMPERATURE_KELVIN, STANDARD_PRESSURE_PASCAL);
        let volume = k * t / p;
        let q = (2.0 * std::f64::consts::PI * mass * k * t / (h * h)).powf(1.5) * volume;
        let entropy_si = k * (q.ln() + 2.5); // J/K per molecule

        let computed_si = thermo.entropy.translational * JOULES_PER_HARTREE;
        assert!(
            (computed_si / entropy_si - 1.0).abs() < 1e-6,
            "atomic-unit path {computed_si:e} J/K against SI {entropy_si:e}"
        );
    }

    /// Argon's standard molar entropy, against the published value.
    ///
    /// A monatomic ideal gas has no rotation and no vibration, so its entropy is
    /// Sackur–Tetrode alone — which makes this a direct check of the whole
    /// translational path against a number anyone can look up.
    #[test]
    fn argon_reproduces_its_standard_molar_entropy() {
        let ctx = Ctx::new();
        let thermo = run(
            &ctx,
            &argon(),
            MolecularGroup::Kh,
            &[],
            1,
            Conditions::default(),
        )
        .expect("thermochemistry");
        // Hartree/K per molecule to J/(mol K).
        let molar = thermo.entropy.total() / qemicore_common::units::HARTREE_PER_KJ_MOL * 1000.0;
        assert!(
            (molar - 154.85).abs() < 0.1,
            "argon S = {molar:.2} J/(mol K), published 154.85"
        );
        assert_eq!(thermo.shape, Shape::Monatomic);
        // Compared exactly, and that is the assertion: these are not small
        // numbers, they are terms the code never adds to. A monatomic gas has
        // no rotation and no vibration, so anything but a literal zero here
        // means a partition function ran that should not have.
        assert_eq!(thermo.entropy.rotational, 0.0);
        assert_eq!(thermo.entropy.vibrational, 0.0);
        assert_eq!(thermo.zero_point_energy, 0.0);
    }

    /// The zero-point energy is the same sum the frequency block reports, and
    /// the thermal energy exceeds it.
    #[test]
    fn the_zero_point_energy_agrees_with_the_frequencies() {
        let ctx = Ctx::new();
        let (mol, wavenumbers) = water();
        let thermo = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &wavenumbers,
            1,
            Conditions::default(),
        )
        .expect("thermochemistry");

        let expected: f64 = wavenumbers
            .iter()
            .map(|w| 0.5 * w / WAVENUMBERS_PER_HARTREE)
            .sum();
        assert!((thermo.zero_point_energy - expected).abs() < 1e-12);
        // At 298 K every mode here is far above kT, so the thermal population
        // adds almost nothing and the internal energy is ZPE plus 3kT of
        // translation and rotation.
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * STANDARD_TEMPERATURE_KELVIN;
        assert!((thermo.thermal_energy - thermo.zero_point_energy - 3.0 * kt).abs() < 1e-5);
    }

    /// Water's standard molar entropy, against the published value.
    ///
    /// `188.8 J/(mol K)` at 298.15 K and one bar. Computed: `189.57`.
    ///
    /// # The 0.77 is the geometry, and it is accounted for
    ///
    /// The discrepancy is not slop in the thermochemistry — it is the
    /// RHF/STO-3G structure this fixture uses. That bond is `0.9894` Angstrom
    /// against an experimental `0.9578`, moments of inertia go as `r^2`, and
    /// the rotational entropy carries `(3/2) R ln(r^2)` of it: `0.81 J/(mol K)`
    /// predicted against `0.77` observed.
    ///
    /// Which is why argon and CO2 are the sharp tests in this module and water
    /// is the integration one. Argon has no geometry to be wrong and lands
    /// exactly; CO2 uses experimental frequencies and an experimental bond
    /// length and lands within `0.06`. Water exercises translation, rotation
    /// with a symmetry number of two, and vibration together — which no
    /// single-term test does — at the cost of carrying its method's own error
    /// into the comparison.
    #[test]
    fn water_reproduces_its_standard_molar_entropy() {
        let ctx = Ctx::new();
        let (mol, wavenumbers) = water();
        let thermo = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &wavenumbers,
            1,
            Conditions::default(),
        )
        .expect("thermochemistry");
        let molar = thermo.entropy.total() / qemicore_common::units::HARTREE_PER_KJ_MOL * 1000.0;
        assert!(
            (molar - 188.8).abs() < 1.0,
            "water S = {molar:.2} J/(mol K), published 188.8"
        );
        assert_eq!(thermo.symmetry_number, Some(2));
        assert_eq!(thermo.shape, Shape::Nonlinear);
    }

    /// The symmetry number reaches the arithmetic, and doubling it lowers the
    /// entropy by exactly `k ln 2`.
    ///
    /// The whole reason the full point group was built. A test that only checked
    /// a total entropy against a reference would pass with the symmetry number
    /// ignored entirely, because the discrepancy is smaller than the harmonic
    /// approximation's own error.
    #[test]
    fn the_symmetry_number_shifts_the_entropy_by_k_ln_sigma() {
        let ctx = Ctx::new();
        let (mol, wavenumbers) = water();
        let at = |group| {
            run(&ctx, &mol, group, &wavenumbers, 1, Conditions::default())
                .expect("thermochemistry")
                .entropy
                .rotational
        };
        // C2v has sigma = 2, Cs has sigma = 1. Nothing else differs.
        let difference = at(MolecularGroup::Cs) - at(MolecularGroup::Cnv(2));
        let expected = BOLTZMANN_HARTREE_PER_KELVIN * 2.0_f64.ln();
        assert!(
            (difference - expected).abs() < 1e-15,
            "got {difference:e}, expected k ln 2 = {expected:e}"
        );
    }

    /// A linear molecule uses the two-degree-of-freedom rotor, and its smallest
    /// moment of inertia vanishes.
    ///
    /// The group and the moments are found by different paths, and here they
    /// agree: a vanishing moment under a linear group.
    #[test]
    fn a_linear_molecule_rotates_about_two_axes() {
        let ctx = Ctx::new();
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, -2.19)).expect("O"),
                Atom::new("C", Point::bohr(0.0, 0.0, 0.0)).expect("C"),
                Atom::new("O", Point::bohr(0.0, 0.0, 2.19)).expect("O"),
            ],
            0,
            1,
        )
        .expect("CO2");
        // 3N - 5 = 4 modes.
        let thermo = run(
            &ctx,
            &mol,
            MolecularGroup::DInfH,
            &[667.0, 667.0, 1333.0, 2349.0],
            1,
            Conditions::default(),
        )
        .expect("thermochemistry");

        assert_eq!(thermo.shape, Shape::Linear);
        assert_eq!(thermo.symmetry_number, Some(2));
        assert!(
            thermo.inertia[0] < crate::project::LINEAR_MOMENT_RATIO * thermo.inertia[2],
            "a linear molecule has no moment about its own axis: {:?}",
            thermo.inertia
        );
        // The two perpendicular moments are equal.
        assert!((thermo.inertia[1] / thermo.inertia[2] - 1.0).abs() < 1e-12);
        // CO2's standard molar entropy is 213.8 J/(mol K), and these are the
        // experimental frequencies and an experimental bond length, so unlike
        // water this comparison folds in no method error. Computed: 213.74.
        let molar = thermo.entropy.total() / qemicore_common::units::HARTREE_PER_KJ_MOL * 1000.0;
        assert!(
            (molar - 213.8).abs() < 0.2,
            "CO2 S = {molar:.2} J/(mol K), published 213.8"
        );
    }

    /// A soft mode is flagged, because the harmonic entropy it contributes is
    /// not one the approximation is entitled to.
    /// Quasi-RRHO leaves a stiff molecule essentially where it was.
    ///
    /// The property that makes it safe to turn on: the damping weight is
    /// `0.9999` at 1000 cm⁻¹, so a molecule with no soft mode gets an entropy
    /// that differs in the fourth digit and nowhere that matters. "Essentially"
    /// and not "exactly" is the honest word, and it is why the model is part of
    /// a job's identity rather than a display option.
    #[test]
    fn quasi_rrho_barely_moves_a_stiff_molecule() {
        let ctx = Ctx::new();
        let (mol, wavenumbers) = water();
        let at = |model| {
            run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &wavenumbers,
                1,
                Conditions {
                    entropy_model: model,
                    ..Conditions::default()
                },
            )
            .expect("thermochemistry")
            .entropy
            .total()
        };
        let (harmonic, quasi) = (at(EntropyModel::Harmonic), at(EntropyModel::QuasiRrho));
        let relative = (quasi - harmonic).abs() / harmonic;
        assert!(
            relative < 1e-4,
            "water has no mode below 2000 cm-1; qRRHO moved its entropy by {relative:.2e}"
        );
        assert!(
            relative > 0.0,
            "the damping weight is not exactly one, so this must not be bitwise equal"
        );
    }

    /// The entropy of an arbitrarily soft mode is **bounded** under quasi-RRHO
    /// and unbounded under the harmonic model.
    ///
    /// This is the whole point of the method, and it is stated as the limit
    /// rather than as a fixed comparison because "quasi-RRHO lowers the
    /// entropy" is *false* in general — near 200 cm⁻¹ the free rotor's entropy
    /// slightly exceeds the harmonic one and the interpolation raises it. The
    /// true statement is about the soft limit.
    #[test]
    fn quasi_rrho_bounds_the_entropy_of_a_vanishing_mode() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let vibrational = |wavenumber: f64, model| {
            run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &[wavenumber, 4140.0, 4391.1],
                1,
                Conditions {
                    entropy_model: model,
                    ..Conditions::default()
                },
            )
            .expect("thermochemistry")
            .entropy
            .vibrational
        };

        let mut previous_harmonic = 0.0;
        for wavenumber in [50.0, 10.0, 1.0, 0.01] {
            let harmonic = vibrational(wavenumber, EntropyModel::Harmonic);
            let quasi = vibrational(wavenumber, EntropyModel::QuasiRrho);
            assert!(
                harmonic > previous_harmonic,
                "the harmonic entropy must grow without bound as the mode softens"
            );
            previous_harmonic = harmonic;
            // 10.98 cal/(mol K) is the limit the averaging moment imposes;
            // 12 leaves room and still fails if the cap is removed.
            let cal = quasi / qemicore_common::units::HARTREE_PER_KJ_MOL * 1000.0 / 4.184;
            assert!(
                cal < 12.0,
                "at {wavenumber} cm-1 quasi-RRHO gave {cal:.2} cal/(mol K), which is \
                 above the cap the averaging moment imposes"
            );
        }
        // And at the softest point the two disagree by a large factor, which is
        // the size of the problem being fixed.
        let harmonic = vibrational(0.01, EntropyModel::Harmonic);
        assert!(harmonic > 2.0 * vibrational(0.01, EntropyModel::QuasiRrho));
    }

    /// The damping function is a half at the cutoff, by construction.
    ///
    /// The one place the fitted constants are visible as arithmetic rather than
    /// as an effect, so it is worth pinning: an exponent or a cutoff typed wrong
    /// changes every quasi-RRHO entropy and nothing else would show it.
    #[test]
    fn the_damping_is_a_half_at_the_cutoff() {
        assert!((damping(LOW_FREQUENCY_WARNING) - 0.5).abs() < 1e-15);
        assert!(damping(10.0) < 1e-3, "near zero well below the cutoff");
        assert!(damping(1000.0) > 0.999, "near one well above it");
        // Monotone, which the fourth power makes true and a sign slip would not.
        assert!(damping(50.0) < damping(100.0) && damping(100.0) < damping(200.0));
    }

    /// The free rotor's entropy is capped as the frequency vanishes, and the cap
    /// is the averaging moment.
    #[test]
    fn the_free_rotor_entropy_is_capped() {
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * STANDARD_TEMPERATURE_KELVIN;
        let cal = |s: f64| s / qemicore_common::units::HARTREE_PER_KJ_MOL * 1000.0 / 4.184;
        // A mode a millionth of a wavenumber: the equivalent moment is enormous
        // and the averaging is doing all the work.
        let vanishing = free_rotor_entropy(1e-6 / WAVENUMBERS_PER_HARTREE, kt);
        assert!(
            (cal(vanishing) - 10.98).abs() < 0.05,
            "the cap is {:.3} cal/(mol K), expected 10.98",
            cal(vanishing)
        );
        // And it is monotone in the frequency, falling as the mode stiffens.
        let soft = free_rotor_entropy(10.0 / WAVENUMBERS_PER_HARTREE, kt);
        let stiff = free_rotor_entropy(1000.0 / WAVENUMBERS_PER_HARTREE, kt);
        assert!(cal(vanishing) > cal(soft) && cal(soft) > cal(stiff));
    }

    #[test]
    fn a_low_frequency_mode_is_reported() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let thermo = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[35.0, 4140.0, 4391.1],
            1,
            Conditions::default(),
        )
        .expect("thermochemistry");
        assert_eq!(thermo.low_frequencies, vec![35.0]);
        // And it dominates: a 35 cm-1 mode contributes more entropy on its own
        // than both O-H stretches together by orders of magnitude.
        let stiff = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[2170.0, 4140.0, 4391.1],
            1,
            Conditions::default(),
        )
        .expect("stiff")
        .entropy
        .vibrational;
        assert!(
            thermo.entropy.vibrational > 100.0 * stiff,
            "soft {:e} against stiff {stiff:e}",
            thermo.entropy.vibrational
        );
    }

    /// An imaginary mode contributes nothing, which is the convention that makes
    /// a transition state's free energy the one everyone quotes.
    #[test]
    fn an_imaginary_mode_is_excluded() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let saddle = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[-1200.0, 4140.0, 4391.1],
            1,
            Conditions::default(),
        )
        .expect("saddle");
        let without = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[1e-300, 4140.0, 4391.1],
            1,
            Conditions::default(),
        )
        .expect("two modes");
        // The imaginary mode adds no zero-point energy at all.
        let expected: f64 = [4140.0, 4391.1_f64]
            .iter()
            .map(|w| 0.5 * w / WAVENUMBERS_PER_HARTREE)
            .sum();
        assert!((saddle.zero_point_energy - expected).abs() < 1e-12);
        assert!(without.zero_point_energy >= saddle.zero_point_energy);
    }

    /// The mode count must match the shape, or the pairing is wrong somewhere
    /// upstream and every term below is describing a different molecule.
    #[test]
    fn a_mismatched_mode_count_is_refused() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let error = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[2170.0, 4140.0],
            1,
            Conditions::default(),
        )
        .expect_err("water has three modes, not two");
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    /// Linear water as a saddle search leaves it — the oxygen `1.2e-6` Bohr off
    /// the H–H axis, strictly `C2v` — is a linear rotor.
    ///
    /// The structure this used to fail on. The vibrational analysis gives it
    /// `3N − 5` frequencies, and the rotor has to be the one those belong to:
    /// under the point group's own shape it was refused as an internal error,
    /// and under a three-axis rotor the moment about the axis (`1e-9`) would
    /// have given a partition function of nothing.
    #[test]
    fn a_nearly_linear_structure_is_a_linear_rotor() {
        let ctx = Ctx::new();
        let at = |offset: f64| {
            Molecule::new(
                vec![
                    Atom::new("O", Point::bohr(0.0, offset, 0.0)).expect("O"),
                    Atom::new("H", Point::bohr(1.797, 0.0, 0.0)).expect("H"),
                    Atom::new("H", Point::bohr(-1.797, 0.0, 0.0)).expect("H"),
                ],
                0,
                1,
            )
            .expect("water")
        };
        let modes = [-2353.2, -2353.2, 4243.1, 4791.7];
        let exact = run(
            &ctx,
            &at(0.0),
            MolecularGroup::DInfH,
            &modes,
            1,
            Conditions::default(),
        )
        .expect("linear water");
        for offset in [1e-8, 1e-7, 1.2e-6, 1e-5, 1e-4] {
            let thermo = run(
                &ctx,
                &at(offset),
                MolecularGroup::Cnv(2),
                &modes,
                1,
                Conditions::default(),
            )
            .unwrap_or_else(|e| panic!("offset {offset:e}: {e}"));
            assert_eq!(thermo.shape, Shape::Linear, "offset {offset:e}");
            assert_eq!(thermo.symmetry_number, Some(2), "it turns onto itself");
            let relative = (thermo.entropy.total() / exact.entropy.total() - 1.0).abs();
            assert!(
                relative < 1e-9,
                "offset {offset:e}: entropy off by {relative:e}"
            );
            assert!((thermo.gibbs / exact.gibbs - 1.0).abs() < 1e-9);
        }
        // Three frequencies for it are the count of a bent molecule, and refused.
        let error = run(
            &ctx,
            &at(1.2e-6),
            MolecularGroup::Cnv(2),
            &modes[1..],
            1,
            Conditions::default(),
        )
        .expect_err("a linear triatomic has four modes");
        assert_eq!(error.code(), "INVALID_INPUT");
        // A bend that is one stays a three-axis rotor.
        let bent = run(
            &ctx,
            &at(0.5),
            MolecularGroup::Cnv(2),
            &modes[1..],
            1,
            Conditions::default(),
        )
        .expect("bent water");
        assert_eq!(bent.shape, Shape::Nonlinear);
    }

    /// The symmetry number of a nearly linear structure is the linear
    /// molecule's, whatever its strict group's is.
    ///
    /// With atoms a tolerance or two off the axis the strict detector finds
    /// rotations about that axis — `C3h`, three, for the symmetric triatomic
    /// here, which is what a BLYP saddle search on water returned — or only a
    /// mirror plane, one, for a structure that turns onto itself. Neither is
    /// the number of ways a linear rotor is counted twice.
    #[test]
    fn a_nearly_linear_structure_has_a_linear_rotors_symmetry_number() {
        let ctx = Ctx::new();
        let triatomic = |ends: [&str; 2], left: f64, right: f64| {
            Molecule::new(
                vec![
                    Atom::new("O", Point::bohr(0.0, 9.4e-7, 5.7e-7)).expect("O"),
                    Atom::new(ends[0], Point::bohr(right, 1.1e-6, 0.0)).expect("end"),
                    Atom::new(ends[1], Point::bohr(-left, 0.0, 0.0)).expect("end"),
                ],
                0,
                1,
            )
            .expect("triatomic")
        };
        let modes = [-2353.2, -2353.2, 4243.1, 4791.7];
        let number = |mol: &Molecule, group| {
            let thermo = run(&ctx, mol, group, &modes, 1, Conditions::default())
                .unwrap_or_else(|e| panic!("{group:?}: {e}"));
            assert_eq!(thermo.shape, Shape::Linear);
            thermo.symmetry_number
        };
        let symmetric = triatomic(["H", "H"], 1.797, 1.797);
        for group in [
            MolecularGroup::Cnh(3),
            MolecularGroup::Cnv(2),
            MolecularGroup::Cs,
            MolecularGroup::C1,
        ] {
            assert_eq!(number(&symmetric, group), Some(2), "{group:?}");
        }
        // Two bonds that differ by more than the strict tolerance are two bonds.
        let uneven = triatomic(["H", "H"], 1.797, 1.797_01);
        // And two different atoms at equal distances are not one atom twice.
        let mixed = triatomic(["H", "F"], 1.797, 1.797);
        for group in [MolecularGroup::Cnh(3), MolecularGroup::Cs] {
            assert_eq!(number(&uneven, group), Some(1), "{group:?}");
            assert_eq!(number(&mixed, group), Some(1), "{group:?}");
        }
    }

    /// A declaration the structure contradicts is still an internal error: a
    /// linear group over a bent structure, and an explicitly declared shape —
    /// which is held to, not reinterpreted — over a structure of the other one.
    #[test]
    fn a_shape_the_structure_contradicts_is_refused() {
        let ctx = Ctx::new();
        let (mol, wavenumbers) = water();
        let error = run(
            &ctx,
            &mol,
            MolecularGroup::DInfH,
            &[1.0, 2.0, 3.0, 4.0],
            1,
            Conditions::default(),
        )
        .expect_err("bent water under a linear group");
        assert_eq!(error.code(), "INTERNAL");

        let masses: Vec<f64> = mol
            .atoms
            .iter()
            .map(|a| qemicore_mol::element::mass(a.z).expect("mass"))
            .collect();
        let error = run_with_stabilizer(
            &ctx,
            &mol,
            &[1.0, 2.0, 3.0, 4.0],
            &masses,
            Conditions::default(),
            Shape::Linear,
            2,
        )
        .expect_err("bent water declared linear");
        assert_eq!(error.code(), "INTERNAL");
        // And the declaration that fits is accepted.
        run_with_stabilizer(
            &ctx,
            &mol,
            &wavenumbers,
            &masses,
            Conditions::default(),
            Shape::Nonlinear,
            2,
        )
        .expect("bent water declared bent");
    }

    #[test]
    fn impossible_conditions_are_refused() {
        let ctx = Ctx::new();
        let (mol, wavenumbers) = water();
        for conditions in [
            Conditions {
                temperature: 0.0,
                ..Conditions::default()
            },
            Conditions {
                temperature: -1.0,
                ..Conditions::default()
            },
            Conditions {
                pressure: 0.0,
                ..Conditions::default()
            },
        ] {
            assert!(
                run(
                    &ctx,
                    &mol,
                    MolecularGroup::Cnv(2),
                    &wavenumbers,
                    1,
                    conditions
                )
                .is_err(),
                "{conditions:?} must be refused"
            );
        }
    }

    /// A triplet carries `k ln 3` of electronic entropy.
    #[test]
    fn the_multiplicity_enters_the_electronic_entropy() {
        let ctx = Ctx::new();
        let (mol, wavenumbers) = water();
        let at = |multiplicity| {
            run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &wavenumbers,
                multiplicity,
                Conditions::default(),
            )
            .expect("thermochemistry")
            .entropy
            .electronic
        };
        // Exactly zero: `k ln 1` is not computed and rounded, it is the term
        // vanishing.
        assert_eq!(at(1), 0.0);
        let expected = BOLTZMANN_HARTREE_PER_KELVIN * 3.0_f64.ln();
        assert!((at(3) - expected).abs() < 1e-18);
    }

    /// The Li et al. enthalpy interpolation, eq 4 and eq 14, against the
    /// per-mode arithmetic written out independently in SI, with the
    /// entropy, the reported ZPE and the inertia untouched.
    #[test]
    fn head_gordon_enthalpy_matches_independent_si_arithmetic() {
        let ctx = Ctx::new();
        let (mol, _) = water();
        let raw = [-300.0, 60.0, 1500.0];
        let temperature = 310.0;
        let base = Conditions {
            temperature,
            frequency_scale: 0.9,
            ..Conditions::default()
        };
        let harmonic = run(&ctx, &mol, MolecularGroup::Cnv(2), &raw, 1, base).unwrap();
        let kt = 1.380_649e-23 * temperature;
        let quantum = |w: f64| 6.626_070_15e-34 * 299_792_458.0 * 100.0 * w;
        let weight = |w: f64| 1.0 / (1.0 + (100.0 / w).powi(4));
        let (mut eq4, mut eq14) = (3.0 * kt, 3.0 * kt);
        for w in [60.0 * 0.9, 1500.0 * 0.9] {
            let (e, wt) = (quantum(w), weight(w));
            let thermal = e / (e / kt).exp_m1();
            eq4 += wt * (0.5 * e + thermal) + (1.0 - wt) * 0.5 * kt;
            eq14 += 0.5 * e + wt * thermal + (1.0 - wt) * 0.5 * kt;
        }
        for (model, expected) in [
            (EnthalpyModel::HeadGordon, eq4),
            (EnthalpyModel::HeadGordonUndampedZpe, eq14),
        ] {
            let quasi = run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                &raw,
                1,
                Conditions {
                    enthalpy_model: model,
                    ..base
                },
            )
            .unwrap();
            assert!(
                (quasi.thermal_energy - expected / JOULES_PER_HARTREE).abs() < 1e-12,
                "{model:?}"
            );
            assert!(
                (quasi.enthalpy
                    - quasi.thermal_energy
                    - BOLTZMANN_HARTREE_PER_KELVIN * temperature)
                    .abs()
                    < 1e-16
            );
            assert_eq!(quasi.entropy, harmonic.entropy);
            assert_eq!(quasi.zero_point_energy, harmonic.zero_point_energy);
            assert_eq!(quasi.inertia, harmonic.inertia);
            assert_eq!(
                quasi.gibbs,
                quasi.enthalpy - temperature * quasi.entropy.total()
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    /// The soft-mode limit the interpolation exists for: a vanishing mode
    /// carries `kT` harmonically and `kT/2` under Li et al., and a stiff
    /// molecule is moved only in the far tail of the damping weight.
    #[test]
    fn head_gordon_enthalpy_gives_half_kt_for_a_vanishing_mode() {
        let ctx = Ctx::new();
        let (mol, stiff) = water();
        let at = |modes: &[f64], model| {
            run(
                &ctx,
                &mol,
                MolecularGroup::Cnv(2),
                modes,
                1,
                Conditions {
                    enthalpy_model: model,
                    ..Conditions::default()
                },
            )
            .unwrap()
        };
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * STANDARD_TEMPERATURE_KELVIN;
        let soft = [1e-3, 4140.0, 4391.1];
        let harmonic = at(&soft, EnthalpyModel::Harmonic);
        let quasi = at(&soft, EnthalpyModel::HeadGordonUndampedZpe);
        // A harmonic oscillator far below kT holds kT; the interpolation
        // hands that mode kT/2, the energy of one free rotational coordinate.
        // (Less half the soft quantum, which the harmonic thermal term lacks.)
        assert!((harmonic.thermal_energy - quasi.thermal_energy - 0.5 * kt).abs() < 1e-8);
        let damped = at(&soft, EnthalpyModel::HeadGordon);
        // Eq 4 also damps zero-point levels: only the stiff modes' far-tail
        // weights and the soft mode's own vanishing quantum differ from eq 14.
        assert!(damped.thermal_energy < quasi.thermal_energy);
        assert!((damped.thermal_energy - quasi.thermal_energy).abs() < 1e-8);
        let relative = (at(&stiff, EnthalpyModel::HeadGordon).enthalpy
            - at(&stiff, EnthalpyModel::Harmonic).enthalpy)
            .abs()
            / at(&stiff, EnthalpyModel::Harmonic).enthalpy;
        assert!(relative < 1e-6 && relative > 0.0, "{relative:e}");
        // The default is the harmonic model, bit for bit.
        assert_eq!(
            Conditions::default().enthalpy_model,
            EnthalpyModel::Harmonic
        );
    }
}
