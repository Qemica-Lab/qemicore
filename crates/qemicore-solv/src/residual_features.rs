//! Physics features of one SMD calculation, for a learned residual correction
//! of the model against experiment.
//!
//! # Why these numbers
//!
//! A Δ-correction of a continuum model learns `ΔG_exp − ΔG_model` as a
//! function of a descriptor. The descriptor that has worked is not a
//! fingerprint of the molecule but the model's own output, taken apart:
//! ML-PCM (Alibakhshi & Hartke 2021) feeds a small regressor the SCRF energy
//! decomposition, the cavity area and volume, the dielectric constant and the
//! base solvation free energy, and cuts a C-PCM error of about 2.9 kcal/mol to
//! 0.4–0.5. Every one of those quantities is a by-product of a run this crate
//! already does, so [`run`] costs one extra surface solve on each of the two
//! densities and no extra SCF.
//!
//! The features, in [`NAMES`] order (energies in kcal/mol, areas in Å²,
//! volumes in Å³):
//!
//! | Name | What it is |
//! |---|---|
//! | `dg_total` | `ΔG_S`, the SMD solvation free energy: the base the correction is applied to |
//! | `dg_electrostatic` | `ΔG_EP`, the solvated minus the gas-phase total energy |
//! | `g_cds` | `G_CDS` |
//! | `rf_solvated` | `½ Σ q V` on the solvated density: polarised solute in polarised solvent |
//! | `rf_gas` | `½ Σ q V` on the gas-phase density: unpolarised solute in its own reaction field |
//! | `distortion` | `ΔG_EP − rf_solvated`: what polarising the solute costs (`⟨Ψ¹|H|Ψ¹⟩ − ⟨Ψ⁰|H|Ψ⁰⟩`) |
//! | `cavity_area` | area of the electrostatic (intrinsic Coulomb radius) cavity |
//! | `cavity_volume` | volume enclosed by that cavity |
//! | `sasa_area` | the CDS term's total solvent-accessible area |
//! | `epsilon` | the solvent's static dielectric constant |
//! | `sigma_m2`, `sigma_m3`, `sigma_m4` | moments `Σ p(σ)A σⁿ` of the σ-profile, (e/Å²)ⁿ Å² |
//! | `net_charge` | the solute's charge |
//! | `n_h` … `n_br` | atom counts of SMD's ten elements |
//! | `n_other` | atoms of any other element (zero unless radii came from elsewhere) |
//!
//! The three reaction-field energies are ML-PCM's "unpolarised solute and
//! polarised solvent", "polarised solute and polarised solvent" and "solute
//! polarisation" terms in this crate's sign convention.
//!
//! # The σ-profile, and what it is not
//!
//! COSMO-RS σ-profiles come from an SCF converged in an ideal conductor. Here
//! the profile is the conductor response ([`conductor::from_cavity`],
//! `f = 1`) to the **SMD-solvated** density on SMD's own Coulomb cavity, with
//! no second SCF. At water's ε the SMD density differs from a conductor's by
//! the factor `(ε−1)/ε ≈ 0.987` in the field that polarised it; for other
//! solvents the difference grows. The profile is a descriptor here, not a
//! COSMO-RS input, and OpenSPGen (Salih *et al.* 2025) found the level of
//! theory behind a σ-profile did not improve a Gaussian-process model built
//! on it. Hydrogen-bond moments need a threshold σ_hb that this module does
//! not take from a source it has read, so only the plain moments are given.
//!
//! # Validity of a model trained on these
//!
//! The numbers depend on the level of theory, the basis, the SMD settings
//! (electrostatic solver, cavity frequency, area resolution) and the
//! solvent. [`stamp_settings`] writes the settings part as one canonical
//! string, which a trained model records and must be compared with before it
//! is applied.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_KCAL_MOL};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use serde::{Deserialize, Serialize};

use crate::cavity;
use crate::conductor::{self, ProfileSettings};
use crate::ief;
use crate::outlying::OutlyingCorrection;
use crate::smd::{self, Smd, Solvent};

/// Version of the feature list; a model trained on another version is
/// refused.
pub const SCHEMA: &str = "qemicore.solv.residual-features/1";

/// Number of features.
pub const COUNT: usize = 25;

/// SMD's ten elements, in the order of the `n_*` counts.
pub const ELEMENTS: [u32; 10] = [1, 6, 7, 8, 9, 14, 15, 16, 17, 35];

/// Feature names, in the order of [`Features::values`].
pub const NAMES: [&str; COUNT] = [
    "dg_total",
    "dg_electrostatic",
    "g_cds",
    "rf_solvated",
    "rf_gas",
    "distortion",
    "cavity_area",
    "cavity_volume",
    "sasa_area",
    "epsilon",
    "sigma_m2",
    "sigma_m3",
    "sigma_m4",
    "net_charge",
    "n_h",
    "n_c",
    "n_n",
    "n_o",
    "n_f",
    "n_si",
    "n_p",
    "n_s",
    "n_cl",
    "n_br",
    "n_other",
];

/// Index of the first element count in [`NAMES`].
const FIRST_COUNT: usize = 14;

/// The two converged calculations the features are read from.
#[derive(Debug, Clone)]
pub struct Input<'a> {
    /// The solute.
    pub molecule: &'a Molecule,
    /// The basis both SCFs used.
    pub basis: &'a BasisSet,
    /// The SMD contribution the solvated SCF converged with.
    pub smd: &'a Smd,
    /// The gas-phase density.
    pub gas_density: Density<'a>,
    /// The gas-phase total energy, Hartree.
    pub gas_total: f64,
    /// The solvated density.
    pub solvated_density: Density<'a>,
    /// The solvated total energy, Hartree (reaction field included).
    pub solvated_total: f64,
}

/// How the features are made.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Settings {
    /// How the σ-profile is binned; the default is Klamt's averaging.
    pub profile: ProfileSettings,
}

/// The features of one calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Features {
    /// [`SCHEMA`].
    pub schema: String,
    /// One value per entry of [`NAMES`].
    pub values: Vec<f64>,
    /// Distinct atomic numbers present, ascending.
    pub elements: Vec<u32>,
    /// `ΔG_S`, Hartree: the base value a correction is added to.
    pub base: f64,
}

impl Features {
    /// The value of the feature called `name`, if there is one.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f64> {
        NAMES
            .iter()
            .position(|candidate| *candidate == name)
            .and_then(|index| self.values.get(index).copied())
    }
}

/// The canonical settings string a trained model records: solver, cavity
/// frequency, area resolution, solvent and the IEF-PCM options (surface
/// solver and double-layer diagonal, as passed to
/// [`smd::run_with_options`]), with every number written so that it
/// round-trips. Two runs whose strings differ are not the same model.
#[must_use]
pub fn stamp_settings(settings: &smd::Settings, options: &ief::Options) -> String {
    let solvent = match settings.solvent {
        Solvent::Water { epsilon } => format!("water(epsilon={epsilon:?})"),
        Solvent::Descriptors(d) => format!(
            "descriptors(epsilon={:?},n={:?},alpha={:?},beta={:?},gamma={:?},phi={:?},psi={:?})",
            d.epsilon,
            d.refractive_index,
            d.acidity,
            d.basicity,
            d.surface_tension,
            d.aromatic_carbon_fraction,
            d.halogen_fraction
        ),
    };
    format!(
        "smd(electrostatics={},frequency={},areas.slices={},solvent={solvent},ief={options:?})",
        settings.electrostatics.name(),
        settings.frequency,
        settings.areas.slices
    )
}

/// The features of one SMD calculation (module documentation).
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite energy or feature; the
/// refusals of [`Smd::report`], [`smd::coulomb_spheres`],
/// [`cavity::from_spheres`], [`conductor::from_cavity`] and
/// [`conductor::sigma_profile`]; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, input: &Input<'_>, settings: &Settings) -> Result<Features> {
    let ctx = ctx.child("residual-features");
    ctx.check_cancelled()?;
    let free = input
        .smd
        .free_energy(input.gas_total, input.solvated_total)?;
    let solvated = input.smd.report(&ctx, &input.solvated_density)?;
    let gas = input.smd.report(&ctx, &input.gas_density)?;

    // SMD's electrostatic cavity, rebuilt from the same spheres and frequency
    // `smd::run` used, for its volume and for the conductor response.
    let smd_settings = input.smd.settings();
    let spheres = smd::coulomb_spheres(input.molecule, &smd_settings.solvent)?;
    let surface = cavity::from_spheres(&ctx, &spheres, smd_settings.frequency)?;
    let per_angstrom2 = BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM;
    let per_angstrom3 = per_angstrom2 * BOHR_PER_ANGSTROM;
    let volume = surface.volume() / per_angstrom3;
    let conductor_surface = conductor::from_cavity(
        &ctx,
        input.molecule,
        input.basis,
        &input.solvated_density,
        surface,
        input.solvated_total,
        OutlyingCorrection::None,
    )?;
    let profile = conductor::sigma_profile(&conductor_surface, settings.profile)?;

    let kcal = |hartree: f64| hartree / HARTREE_PER_KCAL_MOL;
    let mut values = vec![
        kcal(free.total),
        kcal(free.electrostatic),
        kcal(free.cds),
        kcal(solvated.reaction_field_energy),
        kcal(gas.reaction_field_energy),
        kcal(free.electrostatic - solvated.reaction_field_energy),
        solvated.cavity_area / per_angstrom2,
        volume,
        solvated.cds.total_area,
        smd_settings.solvent.epsilon(),
        profile.moment(2),
        profile.moment(3),
        profile.moment(4),
        f64::from(input.molecule.charge),
    ];
    let mut counts = [0.0_f64; ELEMENTS.len() + 1];
    let mut elements: Vec<u32> = Vec::new();
    for atom in &input.molecule.atoms {
        let slot = ELEMENTS
            .iter()
            .position(|z| *z == atom.z)
            .unwrap_or(ELEMENTS.len());
        counts[slot] += 1.0;
        if !elements.contains(&atom.z) {
            elements.push(atom.z);
        }
    }
    elements.sort_unstable();
    values.extend_from_slice(&counts);
    debug_assert_eq!(values.len(), COUNT);
    debug_assert_eq!(NAMES[FIRST_COUNT], "n_h");
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(QError::InvalidInput {
            field: "residual_features".into(),
            message: format!("feature {} is not finite", NAMES[index]),
        });
    }
    Ok(Features {
        schema: SCHEMA.into(),
        values,
        elements,
        base: free.total,
    })
}
