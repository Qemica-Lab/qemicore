//! Complete isotope-resolved harmonic IR sticks from common supplied derivatives.
//!
//! Rebuild the mass-weighted modes for every native isotope assignment, never
//! for an averaged mass. Each raw IR band retains its mode and isotope identity;
//! its mixture strength is the assignment probability times the raw strength.
//! No broadening, symmetry merging, frequency scaling, spin factor or truncation
//! is applied. Supplied derivative/reference provenance is the caller's duty.
//! Ordinary analytic-frequency jobs consume this API through the workflow adapter.
//! [`raman`] adds supplied-gradient Raman composition; the separate workflow
//! adapter obtains its electronic gradients for ordinary isotope Raman jobs.

use crate::vibrations::{self, Infrared, Vibrations};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::{Molecule, isotope::mixture};
use qemicore_tensor::{dense::Matrix, reduce};

pub mod raman;
pub mod thermo;

#[cfg(test)]
mod tests;

/// Versioned supplied-Hessian/dipole-gradient mixture convention.
pub const METHOD: &str = "native-isotope-resolved-harmonic-ir/1";
/// One atom's d(mu_component)/d(x_axis), indexed `[axis][component]`, in e.
/// Dipoles use a common fixed origin; coordinates are in Bohr.
pub type DipoleGradient = [[f64; 3]; 3];

/// Explicit complete work limits; neither selects a truncated approximation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Complete assignment ceiling, in the native enumerator's domain.
    pub max_isotopologues: usize,
    /// Positive ceiling on K*(3N)^3 dense-analysis proxy units.
    /// Not measured FLOPs, solver iterations, wall time or physical accuracy.
    pub max_mode_work: u64,
}

/// Complete retained-plus-serial-scratch admission, before output allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    /// Number of complete ordered isotope assignments.
    pub isotopologues: usize,
    /// Required K*(3N)^3 deterministic dense-analysis proxy units.
    pub mode_work: u64,
    /// Owned composition-model storage and its construction envelope.
    pub mixture_bytes: u64,
    /// Worst-case component modes, bands, sticks and reference copies.
    pub retained_bytes: u64,
    /// Maximum serial native mode/IR scratch, charged separately internally.
    pub scratch_bytes: u64,
    /// Sum of all three envelopes, parent-funded until result drop.
    /// Caller-owned input/copies and process RSS are not included.
    pub required_bytes: u64,
}

/// Complete harmonic and unweighted IR evidence for one ordered assignment.
#[derive(Debug, Clone)]
pub struct Component {
    /// Signed wavenumbers, actual Cartesian modes/effective masses and rigid diagnostics.
    pub vibrations: Vibrations,
    /// Raw harmonic IR derivatives and strengths; nonpositive modes have None.
    pub infrared: Infrared,
}

/// One unbroadened positive-frequency band, including zero-strength bands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stick {
    /// Zero-based native isotope-assignment/component index.
    pub isotopologue: usize,
    /// Zero-based vibrational mode index within that component.
    pub mode: usize,
    /// Raw positive frequency in cm^-1, without scaling or averaging.
    pub wavenumber_cm1: f64,
    /// Unweighted integrated strength in km/mol of this isotopologue.
    pub intensity_km_mol: f64,
    /// Probability times raw strength, in km/mol of the declared mixture.
    pub weighted_intensity_km_mol: f64,
}

/// Complete supplied-data spectrum whose entire conservative quota stays owned.
#[derive(Debug)]
pub struct Spectrum {
    molecule: Molecule,
    hessian: Matrix<f64>,
    dipole_gradient: Vec<DipoleGradient>,
    mixture: mixture::Mixture,
    components: Vec<Component>,
    sticks: Vec<Stick>,
    quote: Quote,
    _memory: Ctx,
}

impl Spectrum {
    /// Original electronic geometry, charge and multiplicity, unchanged.
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }
    /// Original Cartesian Hessian in Hartree/Bohr², not mass-weighted.
    pub fn hessian(&self) -> &Matrix<f64> {
        &self.hessian
    }
    /// Original fixed-origin Cartesian dipole derivative table in e.
    pub fn dipole_gradient(&self) -> &[DipoleGradient] {
        &self.dipole_gradient
    }
    /// Complete raw/normalized source evidence and actual assignment masses.
    pub fn mixture(&self) -> &mixture::Mixture {
        &self.mixture
    }
    /// One complete analysis per assignment, in the same order as the mixture.
    pub fn components(&self) -> &[Component] {
        &self.components
    }
    /// All positive bands, sorted by frequency then component/mode indices.
    pub fn sticks(&self) -> &[Stick] {
        &self.sticks
    }
    /// Complete original work and memory quote.
    pub fn quote(&self) -> Quote {
        self.quote
    }
}

/// Quote the full composition, spectral work and owned output before allocation.
///
/// # Errors
/// Refuses unsupported element/site/assignment domains, zero work ceiling or
/// dense work exceeding the explicit ceiling. Inherits source validation.
pub fn quote(elements: &[u32], settings: Settings) -> Result<Quote> {
    if settings.max_mode_work == 0 {
        return Err(invalid("mode-work ceiling must be positive"));
    }
    let composition = mixture::quote(elements, settings.max_isotopologues)?;
    let atoms = elements.len() as u64;
    let n = 3 * atoms;
    let k = composition.isotopologues as u64;
    // The enumerator bounds N<=128 and K<=65536 before this arithmetic.
    let mode_work = k * n * n * n;
    if mode_work > settings.max_mode_work {
        return Err(QError::TargetUnreachable {
            target: format!(
                "complete isotope modes within {} dense-analysis units",
                settings.max_mode_work
            ),
            achieved: format!("{mode_work} units required; no partial spectrum"),
        });
    }
    let retained_bytes = (2 << 20) + 8 * n * n + 128 * atoms + k * (256 + n * (8 * n + 192));
    let scratch_bytes = vibrations::workspace_bytes(elements.len())?
        .max(128 * atoms + 64 * n)
        .max(1 << 20);
    Ok(Quote {
        isotopologues: composition.isotopologues,
        mode_work,
        mixture_bytes: composition.bytes,
        retained_bytes,
        scratch_bytes,
        required_bytes: composition.bytes + retained_bytes + scratch_bytes,
    })
}

/// Build every assignment's native harmonic modes and probability-weighted IR sticks.
///
/// The caller supplies one common electronic reference's raw Cartesian Hessian
/// and fixed-origin dipole gradient, including nuclear/basis/density response.
/// Input provenance, stationarity and physical model accuracy are not certified.
/// Negative frequencies remain signed and have no IR stick; no mass is averaged.
///
/// # Errors
/// Refuses malformed/nonfinite/asymmetric input, both work-limit failures,
/// memory exhaustion, native numerical failures, weighted-intensity underflow
/// or cancellation. No partial result is returned; all reservations unwind.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    dipole_gradient: &[DipoleGradient],
    settings: Settings,
) -> Result<Spectrum> {
    ctx.check_cancelled()?;
    validate(mol, hessian, dipole_gradient)?;
    let mut elements = [0; mixture::MAX_ATOMS];
    for (z, atom) in elements.iter_mut().zip(&mol.atoms) {
        *z = atom.z;
    }
    let elements = &elements[..mol.len()];
    let quote = quote(elements, settings)?;
    let workspace = ctx
        .reserve_memory(quote.required_bytes)?
        .child("isotope-spectra");
    let retained = workspace.reserve_memory(quote.retained_bytes)?;
    let composition = mixture::run(&workspace, elements, settings.max_isotopologues)?;
    let scratch = workspace.reserve_memory(quote.scratch_bytes)?;
    let mut components = Vec::with_capacity(quote.isotopologues);
    let mut sticks = Vec::with_capacity(quote.isotopologues * 3 * mol.len());
    for (index, assignment) in composition.isotopologues().iter().enumerate() {
        workspace.progress(
            Some(index as u64),
            None,
            Some(index as f64 / quote.isotopologues as f64),
        );
        workspace.check_cancelled()?;
        let modes = vibrations::run_with_masses(&scratch, mol, hessian, &assignment.masses_u)?;
        let infrared = vibrations::infrared_response(&scratch, mol, &modes, |_, direction| {
            contract(dipole_gradient, direction)
        })?
        .bands;
        append_sticks(
            &mut sticks,
            index,
            assignment.probability,
            &modes,
            &infrared,
        )?;
        components.push(Component {
            vibrations: modes,
            infrared,
        });
    }
    sticks.sort_unstable_by(|a, b| {
        a.wavenumber_cm1
            .total_cmp(&b.wavenumber_cm1)
            .then(a.isotopologue.cmp(&b.isotopologue))
            .then(a.mode.cmp(&b.mode))
    });
    workspace.progress(Some(quote.isotopologues as u64), None, Some(1.0));
    workspace.check_cancelled()?;
    Ok(Spectrum {
        molecule: mol.clone(),
        hessian: hessian.clone(),
        dipole_gradient: dipole_gradient.to_vec(),
        mixture: composition,
        components,
        sticks,
        quote,
        _memory: retained,
    })
}

fn validate(mol: &Molecule, hessian: &Matrix<f64>, gradient: &[DipoleGradient]) -> Result<()> {
    mol.validate()?;
    if mol.is_empty()
        || mol.len() > mixture::MAX_ATOMS
        || mol.atoms.iter().any(|a| {
            [a.position.x, a.position.y, a.position.z]
                .iter()
                .any(|v| !v.is_finite())
        })
    {
        return Err(invalid("require 1..=128 finite H-Ar sites"));
    }
    let n = 3 * mol.len();
    if hessian.rows() != n
        || hessian.cols() != n
        || !hessian.all_finite()
        || !hessian.is_symmetric(1e-9)
        || gradient.len() != mol.len()
        || gradient.iter().flatten().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "require a finite symmetric 3N Hessian and one finite Cartesian dipole gradient per atom",
        ));
    }
    Ok(())
}

fn contract(gradient: &[DipoleGradient], direction: &[[f64; 3]]) -> Result<[f64; 3]> {
    let mut response = [0.0; 3];
    for (component, value) in response.iter_mut().enumerate() {
        *value = reduce::try_sum_in_order(
            0.0,
            gradient.iter().zip(direction).flat_map(|(g, d)| {
                (0..3).map(move |axis| Ok::<_, QError>(g[axis][component] * d[axis]))
            }),
        )?;
    }
    Ok(response)
}

fn append_sticks(
    sticks: &mut Vec<Stick>,
    index: usize,
    probability: f64,
    modes: &Vibrations,
    ir: &Infrared,
) -> Result<()> {
    for (mode, (&wavenumber, &intensity)) in
        modes.wavenumbers.iter().zip(&ir.intensities).enumerate()
    {
        let Some(intensity) = intensity else {
            continue;
        };
        let weighted = probability * intensity;
        if !weighted.is_finite() || (intensity > 0.0 && weighted == 0.0) {
            return Err(QError::Numeric {
                operation: "isotope_spectra".into(),
                message: "unrepresentable positive weighted IR strength".into(),
            });
        }
        sticks.push(Stick {
            isotopologue: index,
            mode,
            wavenumber_cm1: wavenumber,
            intensity_km_mol: intensity,
            weighted_intensity_km_mol: weighted,
        });
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "isotope_spectra".into(),
        message: message.into(),
    }
}
