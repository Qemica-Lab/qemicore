//! Explicit harmonic-mode replacement by caller-supplied native rotor spectra.
//!
//! Selected modes are excluded before harmonic summation, so their ZPE, thermal
//! energy, entropy and low-frequency diagnostics cannot be counted twice.
//! The remaining harmonic record is kept separate from torsional contributions.
//! Supplied potential offsets must refer to the same molecular electronic energy;
//! their ground energies are not automatically harmonic zero-point energies.
//! This adapter does not certify rotor basis convergence or mode assignments.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::{
    Molecule,
    symmetry::{self, MolecularGroup},
};
use qemicore_tensor::workspace::Reservation;

use super::{Spectrum, Thermal, finite, invalid};
use crate::thermo::{self, Conditions, Thermochemistry};

/// Maximum number of independently supplied one-dimensional rotors.
pub const MAX_REPLACEMENTS: usize = 64;
const MAX_ATOMS: usize = 128;

/// An explicit zero-based position in the original normal-frequency array.
#[derive(Debug, Clone, Copy)]
pub struct Replacement<'a> {
    /// Mode to exclude; its supplied raw frequency must be strictly positive.
    pub mode: usize,
    /// Native finite-basis spectrum, not implicitly converged or isotope-adjusted.
    pub spectrum: &'a Spectrum,
}

/// One removed harmonic mode and its added torsional statistics.
#[derive(Debug, Clone)]
pub struct Contribution {
    /// Original zero-based mode index; records are sorted by this index.
    pub mode: usize,
    /// Unscaled original frequency in reciprocal centimetres.
    pub raw_wavenumber_cm1: f64,
    /// Maximum absolute Fourier wave number of the supplied spectrum.
    pub cutoff: u32,
    /// Explicit conventional symmetry divisor; not nuclear-spin statistics.
    pub symmetry: u32,
    /// Supplied potential constant in Hartree; no minimum is inferred.
    pub potential_offset_hartree: f64,
    /// Measured algebraic eigenpair residual in Hartree, not a tail bound.
    pub eigenpair_residual_hartree: f64,
    /// Finite-level statistics at the molecular thermochemistry temperature.
    pub thermal: Thermal,
}

/// A molecular correction with harmonic and torsional terms distinguished.
/// Output vectors become caller-owned when the call returns.
#[derive(Debug, Clone)]
pub struct Corrected {
    /// Translation, rotation, electronics and only the unreplaced harmonic modes.
    /// Its entropy model/scales apply only to those harmonic modes.
    pub harmonic: Thermochemistry,
    /// Explicit torsional contributions, in ascending original mode order.
    pub rotors: Vec<Contribution>,
    /// Remaining harmonic ZPE plus supplied-offset rotor ground energies, Eh.
    /// This is not labelled a total ZPE without a common minimum-energy reference.
    pub ground_energy_correction: f64,
    /// Total `U - E_elec`, including ground energies, in Hartree.
    pub thermal_energy: f64,
    /// Total `H - E_elec`, Hartree; includes the molecular ideal-gas PV term once.
    pub enthalpy: f64,
    /// Total entropy, including distinct harmonic and torsional terms, Hartree/K.
    pub entropy: f64,
    /// Total `G - E_elec = H - E_elec - T S`, Hartree.
    pub gibbs: f64,
}

/// Peak for mode copying, ordered records and ordinary-mass thermochemistry.
/// Inputs, supplied spectra and returned storage after the call are caller-owned.
///
/// # Errors
/// Refuses more than 128 atoms, 384 modes or 64 replacements and empty molecules.
pub fn workspace_bytes(atoms: usize, modes: usize, replacements: usize) -> Result<u64> {
    sizes(atoms, modes, replacements)?;
    owned_bytes(modes, replacements)
        .checked_add(thermo::workspace_bytes(atoms, modes)?)
        .ok_or_else(|| invalid("replacement workspace overflow"))
}

/// Explicit-mass peak, including the existing mass-preserving symmetry planner.
/// Planning may reserve native symmetry candidate scratch, but retains nothing.
///
/// # Errors
/// Propagates size/mass/geometry, memory and cancellation errors.
pub fn workspace_bytes_with_masses(
    ctx: &Ctx,
    mol: &Molecule,
    masses_u: &[f64],
    modes: usize,
    replacements: usize,
) -> Result<u64> {
    sizes(mol.len(), modes, replacements)?;
    let symmetry = symmetry::mass_workspace_bytes(ctx, mol, masses_u)?;
    owned_bytes(modes, replacements)
        .checked_add(symmetry.max(thermo::workspace_bytes(mol.len(), modes)?))
        .ok_or_else(|| invalid("replacement isotope workspace overflow"))
}

/// Compose explicit native rotors with remaining ordinary-mass thermochemistry.
/// Empirical frequency scales and quasi-RRHO affect only unreplaced modes.
/// Empty selections reproduce ordinary numerical results; inputs are unchanged.
///
/// # Errors
/// Refuses malformed/duplicate/nonpositive selections, excessive sizes, invalid
/// native inputs, memory exhaustion, cancellation and nonfinite totals.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    group: MolecularGroup,
    wavenumbers: &[f64],
    multiplicity: u32,
    conditions: Conditions,
    replacements: &[Replacement<'_>],
) -> Result<Corrected> {
    validate(ctx, mol, wavenumbers, conditions, replacements)?;
    let bytes = workspace_bytes(mol.len(), wavenumbers.len(), replacements.len())?;
    compose(ctx, wavenumbers, replacements, bytes, |remaining| {
        thermo::run(ctx, mol, group, remaining, multiplicity, conditions)
    })
}

/// Compose rotors with mass-preserving molecular rotational symmetry.
/// Frequencies and supplied rotor inertia/potential must already correspond to
/// these masses; no isotope rescaling of a supplied rotor spectrum is inferred.
///
/// # Errors
/// Propagates [`run`] refusals plus explicit-mass symmetry errors.
pub fn run_with_masses(
    ctx: &Ctx,
    mol: &Molecule,
    wavenumbers: &[f64],
    multiplicity: u32,
    conditions: Conditions,
    masses_u: &[f64],
    replacements: &[Replacement<'_>],
) -> Result<Corrected> {
    validate(ctx, mol, wavenumbers, conditions, replacements)?;
    let bytes =
        workspace_bytes_with_masses(ctx, mol, masses_u, wavenumbers.len(), replacements.len())?;
    compose(ctx, wavenumbers, replacements, bytes, |remaining| {
        thermo::run_with_masses(ctx, mol, remaining, multiplicity, conditions, masses_u)
    })
}

fn sizes(atoms: usize, modes: usize, replacements: usize) -> Result<()> {
    if !(1..=MAX_ATOMS).contains(&atoms)
        || modes > 3 * MAX_ATOMS
        || replacements > MAX_REPLACEMENTS
        || replacements > modes
    {
        return Err(invalid(
            "replacement domain: 1..=128 atoms, at most 384 modes and 64 selections",
        ));
    }
    Ok(())
}

fn owned_bytes(modes: usize, replacements: usize) -> u64 {
    // Callers first validate the small structural bounds. Cover the copied
    // frequencies, sort indices and all result records with no Vec growth.
    let bytes = modes * size_of::<f64>()
        + replacements * (size_of::<Contribution>() + size_of::<usize>())
        + 4096;
    ((bytes as u64 + (1 << 20) - 1) >> 20) << 20
}

fn validate(
    ctx: &Ctx,
    mol: &Molecule,
    wavenumbers: &[f64],
    conditions: Conditions,
    replacements: &[Replacement<'_>],
) -> Result<()> {
    ctx.check_cancelled()?;
    sizes(mol.len(), wavenumbers.len(), replacements.len())?;
    mol.validate()?;
    conditions.validate()?;
    if wavenumbers.iter().any(|w| !w.is_finite()) {
        return Err(invalid("all original frequencies must be finite"));
    }
    for (i, replacement) in replacements.iter().enumerate() {
        ctx.check_cancelled()?;
        if wavenumbers.get(replacement.mode).is_none_or(|w| *w <= 0.)
            || replacements[..i].iter().any(|r| r.mode == replacement.mode)
        {
            return Err(invalid(
                "selected modes must be distinct in-range positive frequencies",
            ));
        }
    }
    Ok(())
}

fn compose(
    ctx: &Ctx,
    wavenumbers: &[f64],
    replacements: &[Replacement<'_>],
    bytes: u64,
    harmonic: impl FnOnce(&[f64]) -> Result<Thermochemistry>,
) -> Result<Corrected> {
    ctx.check_cancelled()?;
    ctx.memory().check(bytes)?;
    let _memory = Reservation::new(ctx, owned_bytes(wavenumbers.len(), replacements.len()))?;
    let mut remaining = wavenumbers.to_vec();
    let mut order: Vec<_> = (0..replacements.len()).collect();
    order.sort_unstable_by_key(|&i| replacements[i].mode);
    for r in replacements {
        remaining[r.mode] = 0.;
    }
    let harmonic = harmonic(&remaining)?;
    let mut ground = harmonic.zero_point_energy;
    let mut energy = harmonic.thermal_energy;
    let mut enthalpy = harmonic.enthalpy;
    let mut entropy = harmonic.entropy.total();
    let mut rotors = Vec::with_capacity(replacements.len());
    for i in order {
        ctx.check_cancelled()?;
        let r = replacements[i];
        let thermal = r.spectrum.thermal(ctx, harmonic.conditions.temperature)?;
        ground = finite(ground + thermal.ground_energy)?;
        energy = finite(energy + thermal.energy)?;
        enthalpy = finite(enthalpy + thermal.energy)?;
        entropy = finite(entropy + thermal.entropy)?;
        rotors.push(Contribution {
            mode: r.mode,
            raw_wavenumber_cm1: wavenumbers[r.mode],
            cutoff: r.spectrum.cutoff,
            symmetry: r.spectrum.symmetry,
            potential_offset_hartree: r.spectrum.offset,
            eigenpair_residual_hartree: r.spectrum.residual,
            thermal,
        });
    }
    let gibbs = if rotors.is_empty() {
        harmonic.gibbs
    } else {
        finite(enthalpy - harmonic.conditions.temperature * entropy)?
    };
    ctx.check_cancelled()?;
    Ok(Corrected {
        harmonic,
        rotors,
        ground_energy_correction: ground,
        thermal_energy: energy,
        enthalpy,
        entropy,
        gibbs,
    })
}

#[cfg(test)]
mod tests;
