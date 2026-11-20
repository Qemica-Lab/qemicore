//! Fixed-composition isotope thermochemical corrections with explicit species counting.
//!
//! Borrow complete actual isotope modes and the corresponding proper-action
//! partition. Check local harmonic covariance and within-species consistency,
//! evaluate native component corrections with actual stabilizers, and add ideal
//! species mixing entropy once. No masses, frequencies or source probabilities
//! are averaged or renormalized. Electronic energy is not part of this API.

use super::Spectrum;
use crate::{isotope_species::Partition, proper_symmetry, thermo as rrho};
use qemicore_common::{QError, Result, ctx::Ctx, units::BOLTZMANN_HARTREE_PER_KELVIN};
use qemicore_tensor::reduce;

mod agreement;
mod model;
#[cfg(test)]
mod tests;

pub use agreement::OrbitAgreement;
pub use model::{ModelCheck, ModelOperation};

/// Native components, complete local action and fixed-composition ideal mixing.
pub const METHOD: &str = "native-fixed-composition-isotope-thermochemistry/1";

/// Explicit thermal conditions, local consistency tolerances and tensor work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Existing component RRHO/quasi-RRHO and empirical scaling conventions.
    pub conditions: rrho::Conditions,
    /// Maximum entrywise Hessian covariance residual divided by max |H_ij|.
    pub hessian_relative_tolerance: f64,
    /// Maximum absolute sorted-frequency difference within an orbit, cm^-1.
    pub frequency_tolerance_cm1: f64,
    /// Maximum principal-moment difference divided by the largest member moment.
    pub inertia_relative_tolerance: f64,
    /// Maximum ZPE/U/H/G difference within an orbit, Hartree.
    pub energy_tolerance_hartree: f64,
    /// Maximum difference in any component entropy term, Hartree/K.
    pub entropy_tolerance_hartree_per_kelvin: f64,
    /// Positive ceiling on the conservative (G+2)*81*N^2 tensor-work proxy.
    pub max_symmetry_work: u64,
}

impl Settings {
    fn validate(self) -> Result<()> {
        self.conditions.validate()?;
        for value in [
            self.hessian_relative_tolerance,
            self.frequency_tolerance_cm1,
            self.inertia_relative_tolerance,
            self.energy_tolerance_hartree,
            self.entropy_tolerance_hartree_per_kelvin,
        ] {
            if !value.is_finite() || value < 0. {
                return Err(invalid(
                    "all consistency tolerances must be finite and nonnegative",
                ));
            }
        }
        if self.max_symmetry_work == 0 {
            return Err(invalid("symmetry-work ceiling must be positive"));
        }
        Ok(())
    }
}

/// Additional retained output and separately funded serial thermal/reduction scratch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    /// Complete original isotope assignment count.
    pub assignments: usize,
    /// Conservative tensor-work proxy including up to two kernel checks.
    pub symmetry_work: u64,
    /// Retained components, model checks and orbit diagnostics.
    pub retained_bytes: u64,
    /// Native component evaluation and serial probability-weighting scratch.
    pub scratch_bytes: u64,
    /// Added parent quota held through drop; both borrowed parents are additional.
    pub required_bytes: u64,
}

/// Mixture entropy, in Hartree/K per molecule of the declared composition model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entropy {
    /// Probability-weighted translational, rotational, vibrational and electronic terms.
    pub components: rrho::Entropy,
    /// Ideal species dilution entropy; counted once over proper-action orbits.
    pub mixing: f64,
}
impl Entropy {
    /// Weighted component entropy plus species mixing.
    pub fn total(self) -> f64 {
        self.components.total() + self.mixing
    }
}

/// Corrections to the common electronic energy, in Hartree per mixture molecule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corrections {
    /// Probability-weighted actual-isotope zero-point correction.
    pub zero_point_energy: f64,
    /// Probability-weighted U-E_elec, including zero-point energy.
    pub thermal_energy: f64,
    /// Probability-weighted H-E_elec at the common total pressure.
    pub enthalpy: f64,
    /// H correction minus T times complete mixture entropy.
    pub gibbs: f64,
    /// Component and mixing entropy, Hartree/K.
    pub entropy: Entropy,
}

/// Complete native mixture correction with independently live immutable parents.
#[derive(Debug)]
pub struct Thermochemistry<'a> {
    source: &'a Spectrum,
    partition: &'a Partition<'a>,
    settings: Settings,
    shape: rrho::Shape,
    components: Vec<rrho::Thermochemistry>,
    model_checks: Vec<ModelCheck>,
    agreement: Vec<OrbitAgreement>,
    corrections: Corrections,
    quote: Quote,
    _memory: Ctx,
}
impl Thermochemistry<'_> {
    /// Original molecule, common Hessian and every actual isotope mode/band.
    pub fn source(&self) -> &Spectrum {
        self.source
    }
    /// Complete species maps, stabilizers, probabilities and original geometric action.
    pub fn partition(&self) -> &Partition<'_> {
        self.partition
    }
    /// Actual component thermal and numerical acceptance controls.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Common resolved rigid-body shape, independently checked against inertia.
    pub fn shape(&self) -> rrho::Shape {
        self.shape
    }
    /// Raw corrections in unchanged original assignment order, without mixing terms.
    pub fn components(&self) -> &[rrho::Thermochemistry] {
        &self.components
    }
    /// Every fitted proper operation and continuous-kernel covariance check.
    pub fn model_checks(&self) -> &[ModelCheck] {
        &self.model_checks
    }
    /// Maximum measured within-orbit deviations, in original orbit order.
    pub fn agreement(&self) -> &[OrbitAgreement] {
        &self.agreement
    }
    /// Probability-weighted corrections with species mixing counted exactly once.
    pub fn corrections(&self) -> Corrections {
        self.corrections
    }
    /// Additional retained-plus-scratch envelope and explicit work proxy.
    pub fn quote(&self) -> Quote {
        self.quote
    }
}

/// Validate parent correspondence and quote all added memory/work before allocation.
///
/// # Errors
/// Refuses inconsistent parents, invalid conditions/controls, exceeded tensor
/// work or unaddressable storage. Does not spend either parent's existing quota.
pub fn quote(source: &Spectrum, partition: &Partition<'_>, settings: Settings) -> Result<Quote> {
    settings.validate()?;
    if !std::ptr::eq(source.mixture(), partition.mixture())
        || source.molecule() != partition.group().molecule()
    {
        return Err(invalid(
            "require the spectrum's exact mixture object and matching group geometry/state",
        ));
    }
    quote_counts(
        source.molecule().len(),
        source.components().len(),
        partition.group().operations().len(),
        settings,
    )
}

/// Shape-only added admission before electronic work or source construction.
///
/// `group_order` is an actual order or a conservative bound, not a certification
/// of geometry or covariance. Existing spectrum/group/partition quotas are extra.
///
/// # Errors
/// Inherits complete isotope/mode-domain refusals and the added work/storage checks.
pub fn quote_request(
    elements: &[u32],
    spectrum: super::Settings,
    group_order: usize,
    settings: Settings,
) -> Result<Quote> {
    settings.validate()?;
    let source = super::quote(elements, spectrum)?;
    quote_counts(elements.len(), source.isotopologues, group_order, settings)
}

fn quote_counts(
    atoms: usize,
    assignments: usize,
    group_order: usize,
    settings: Settings,
) -> Result<Quote> {
    if !(1..=proper_symmetry::MAX_GROUP_ORDER).contains(&group_order) {
        return Err(invalid("group order must be in 1..=65536"));
    }
    let n = atoms as u64;
    let k = assignments as u64;
    let g = group_order as u64;
    let symmetry_work = (g + 2) * 81 * n * n;
    if symmetry_work > settings.max_symmetry_work {
        return Err(unreachable(
            "complete harmonic covariance within tensor-work ceiling",
            format!("{symmetry_work} proxy units required; no partial correction"),
        ));
    }
    let retained_bytes = (2 << 20) + 64 * n * n + 256 * (g + 2) + k * (768 + 64 * n);
    let scratch_bytes = (1 << 20) + 8 * k + rrho::workspace_bytes(atoms, 3 * atoms)?;
    let required_bytes = retained_bytes + scratch_bytes;
    isize::try_from(required_bytes)
        .map_err(|_| invalid("unaddressable isotope thermochemistry storage"))?;
    Ok(Quote {
        assignments,
        symmetry_work,
        retained_bytes,
        scratch_bytes,
        required_bytes,
    })
}

/// Evaluate complete actual-assignment corrections and add ideal species mixing.
///
/// The caller must establish an isolated common electronic reference and the
/// suitability of its geometry/Hessian. Local covariance and agreement are
/// numerical evidence, not a stationarity, full-Hamiltonian or physical-accuracy
/// certificate. Native empirical scaling and nonpositive-mode exclusion remain
/// explicit; no minimum, isotope-exchange equilibrium or nuclear-spin sector is
/// inferred. This does not perform electronic calculations or mutate spectra.
///
/// # Errors
/// Refuses mismatched parents, malformed controls, work/memory exhaustion,
/// unresolved shape, failed local-model/agreement checks, numerical failures,
/// nonrepresentable weighted contributions or cancellation; no partial result.
pub fn run<'a>(
    ctx: &Ctx,
    source: &'a Spectrum,
    partition: &'a Partition<'a>,
    settings: Settings,
) -> Result<Thermochemistry<'a>> {
    ctx.check_cancelled()?;
    let quote = quote(source, partition, settings)?;
    let workspace = ctx
        .reserve_memory(quote.required_bytes)?
        .child("isotope-thermo");
    let retained = workspace.reserve_memory(quote.retained_bytes)?;
    let scratch = workspace.reserve_memory(quote.scratch_bytes)?;
    let shape = model::shape(source)?;
    let model_checks = model::check(
        &scratch.child("model"),
        source,
        partition,
        shape,
        settings.hessian_relative_tolerance,
    )?;
    let mut components = Vec::with_capacity(quote.assignments);
    for (index, member) in source.mixture().isotopologues().iter().enumerate() {
        workspace.progress(Some(index as u64), None, None);
        workspace.check_cancelled()?;
        let correction = rrho::run_with_stabilizer(
            &scratch,
            source.molecule(),
            &source.components()[index].vibrations.wavenumbers,
            &member.masses_u,
            settings.conditions,
            shape,
            partition.assignments()[index].stabilizer_operations.len(),
        )?;
        components.push(correction);
    }
    let agreement = agreement::check(
        &workspace.child("agreement"),
        source,
        partition,
        &components,
        settings,
    )?;
    let corrections = combine(
        &workspace.child("combine"),
        source,
        partition,
        &components,
        settings.conditions.temperature,
    )?;
    workspace.progress(Some(quote.assignments as u64), None, Some(1.0));
    workspace.check_cancelled()?;
    Ok(Thermochemistry {
        source,
        partition,
        settings,
        shape,
        components,
        model_checks,
        agreement,
        corrections,
        quote,
        _memory: retained,
    })
}

fn combine(
    ctx: &Ctx,
    source: &Spectrum,
    partition: &Partition<'_>,
    components: &[rrho::Thermochemistry],
    temperature: f64,
) -> Result<Corrections> {
    ctx.progress(Some(0), None, None);
    ctx.check_cancelled()?;
    let weighted = |get: fn(&rrho::Thermochemistry) -> f64| -> Result<f64> {
        let mut terms = Vec::with_capacity(components.len());
        for (member, component) in source.mixture().isotopologues().iter().zip(components) {
            ctx.check_cancelled()?;
            terms.push(weight(member.probability, get(component))?);
        }
        finite(reduce::sum(&terms))
    };
    let zero_point_energy = weighted(|c| c.zero_point_energy)?;
    let thermal_energy = weighted(|c| c.thermal_energy)?;
    let enthalpy = weighted(|c| c.enthalpy)?;
    let components = rrho::Entropy {
        translational: weighted(|c| c.entropy.translational)?,
        rotational: weighted(|c| c.entropy.rotational)?,
        vibrational: weighted(|c| c.entropy.vibrational)?,
        electronic: weighted(|c| c.entropy.electronic)?,
    };
    let mut terms = Vec::with_capacity(partition.orbits().len());
    for orbit in partition.orbits() {
        ctx.check_cancelled()?;
        terms.push(weight(orbit.probability, orbit.probability.ln())?);
    }
    let raw = reduce::sum(&terms);
    let mixing = if raw == 0. {
        0.
    } else {
        weight(BOLTZMANN_HARTREE_PER_KELVIN, -raw)?
    };
    let entropy = Entropy { components, mixing };
    finite(entropy.total())?;
    let gibbs = finite(enthalpy - temperature * entropy.total())?;
    Ok(Corrections {
        zero_point_energy,
        thermal_energy,
        enthalpy,
        gibbs,
        entropy,
    })
}

fn weight(probability: f64, value: f64) -> Result<f64> {
    let weighted = finite(probability * value)?;
    if value != 0. && weighted == 0. {
        return Err(numeric("weighted nonzero contribution underflowed"));
    }
    Ok(weighted)
}
fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(numeric("unrepresentable thermochemical value"))
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: METHOD.into(),
        message: message.into(),
    }
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "isotope_thermo".into(),
        message: message.into(),
    }
}
fn unreachable(target: &str, achieved: String) -> QError {
    QError::TargetUnreachable {
        target: target.into(),
        achieved,
    }
}
