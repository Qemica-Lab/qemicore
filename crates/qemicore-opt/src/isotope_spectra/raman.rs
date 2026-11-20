//! Complete isotope Raman composition from a common supplied tensor gradient.
//!
//! The immutable source spectrum owns the actual masses and modes. Its electronic
//! correspondence with the supplied polarizability gradient is the caller's duty.
//! Reuse native static Raman invariants and off-resonant cross sections, without
//! another mode calculation, synthetic finite differences or frequency averaging.
use super::Spectrum as IsotopeSpectrum;
use crate::{raman as scattering, vibrations};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::reduce;

pub use scattering::Settings;

#[cfg(test)]
mod tests;

/// Versioned common-gradient, complete-isotope scattering convention.
pub const METHOD: &str = "native-isotope-resolved-harmonic-raman/1";
/// d(alpha_ij)/d(x_axis), indexed nuclear axis/tensor row/tensor column, a0^2.
pub type PolarizabilityGradient = [[[f64; 3]; 3]; 3];

/// Additional memory beyond the borrowed, already admitted isotope spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    /// Worst-case retained gradients, component arrays and weighted sticks.
    pub retained_bytes: u64,
    /// Serial native cross-section scratch, separate from retained output.
    pub scratch_bytes: u64,
    /// Additional parent quota held until this result drops; excludes source quota.
    pub required_bytes: u64,
}

/// Complete raw mass-normal activity and absolute scattering for one assignment.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    /// Raw tensors, activities and depolarization ratios; zero electronic callbacks.
    pub raman: vibrations::Raman,
    /// Unweighted component cross sections in a0^2/sr, with actual conditions.
    pub cross_sections: scattering::Spectrum,
}

/// Positive vibrational band with probability-weighted scattered-light channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stick {
    /// Zero-based original ordered isotope assignment.
    pub isotopologue: usize,
    /// Zero-based original harmonic mode.
    pub mode: usize,
    /// Positive unscaled vibrational shift, cm^-1; not scattered photon frequency.
    pub wavenumber_cm1: f64,
    /// Channel energies are unchanged; power/photon areas are multiplied by the
    /// assignment probability, in a0^2/sr per molecule of the declared mixture.
    pub weighted: scattering::Line,
}

/// Added Raman output borrowing the complete source and retaining its own quota.
#[derive(Debug)]
pub struct Spectrum<'a> {
    source: &'a IsotopeSpectrum,
    gradient: Vec<PolarizabilityGradient>,
    settings: Settings,
    components: Vec<Component>,
    sticks: Vec<Stick>,
    quote: Quote,
    _memory: Ctx,
}

impl Spectrum<'_> {
    /// Borrowed immutable isotope/Hessian/mode/source evidence, not copied.
    pub fn source(&self) -> &IsotopeSpectrum {
        self.source
    }
    /// Original common tensor gradient, before permitted numerical symmetrization.
    pub fn polarizability_gradient(&self) -> &[PolarizabilityGradient] {
        &self.gradient
    }
    /// Explicit photon/thermal energies; independent of thermochemistry settings.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Raw activity and scattering evidence, in original isotope assignment order.
    pub fn components(&self) -> &[Component] {
        &self.components
    }
    /// Weighted positive bands, sorted by vibrational shift then assignment/mode.
    pub fn sticks(&self) -> &[Stick] {
        &self.sticks
    }
    /// Additional quota, excluding the source's existing live quota.
    pub fn quote(&self) -> Quote {
        self.quote
    }
}

/// Quote all added retained arrays and maximum serial native scratch.
///
/// # Errors
/// Refuses output storage exceeding the platform's addressable allocation size.
pub fn quote(source: &IsotopeSpectrum) -> Result<Quote> {
    quote_counts(source.molecule().len(), source.components().len())
}

/// Quote additional Raman storage before constructing an electronic or isotope
/// spectrum. This validates the same complete source/work domain as the IR layer;
/// its existing source-spectrum quota must be funded separately.
///
/// # Errors
/// Inherits unsupported element/assignment/work refusals and rejects output
/// storage exceeding the platform's addressable allocation size.
pub fn quote_request(elements: &[u32], settings: super::Settings) -> Result<Quote> {
    let source = super::quote(elements, settings)?;
    quote_counts(elements.len(), source.isotopologues)
}

fn quote_counts(atoms: usize, isotopologues: usize) -> Result<Quote> {
    let atoms = atoms as u64;
    let n = 3 * atoms;
    let k = isotopologues as u64;
    // Validated source bounds N<=128, K<=65536 make the arithmetic bounded.
    let retained_bytes = (1 << 20) + 216 * atoms + k * (256 + 512 * n);
    let scratch_bytes = scattering::workspace_bytes(
        usize::try_from(n).map_err(|_| invalid("mode count exceeds addressable storage"))?,
    )?;
    let required_bytes = retained_bytes + scratch_bytes;
    isize::try_from(required_bytes)
        .map_err(|_| invalid("Raman output exceeds addressable storage"))?;
    Ok(Quote {
        retained_bytes,
        scratch_bytes,
        required_bytes,
    })
}

/// Contract the common gradient along every actual isotope mode and weight all channels.
///
/// The gradient must belong to the source geometry, electronic model and fixed
/// laboratory frame. Array checks do not establish this provenance or accuracy.
/// Nonpositive modes have no band; dark bands and closed/zero-temperature channel
/// semantics follow the existing native Raman kernel. There is no line merging,
/// spin factor, broadening, frequency scaling or mixture thermochemistry.
///
/// # Errors
/// Refuses invalid conditions/gradients, numerical overflow, positive weighting
/// underflow, insufficient additional memory or cancellation; no partial output.
pub fn run<'a>(
    ctx: &Ctx,
    source: &'a IsotopeSpectrum,
    gradient: &[PolarizabilityGradient],
    settings: Settings,
) -> Result<Spectrum<'a>> {
    ctx.check_cancelled()?;
    settings.validate()?;
    validate(source.molecule().len(), gradient)?;
    let quote = quote(source)?;
    let workspace = ctx
        .reserve_memory(quote.required_bytes)?
        .child("isotope-raman");
    let retained = workspace.reserve_memory(quote.retained_bytes)?;
    let scratch = workspace.reserve_memory(quote.scratch_bytes)?;
    let mut components = Vec::with_capacity(source.components().len());
    let mut sticks = Vec::with_capacity(source.components().len() * 3 * source.molecule().len());
    for (index, component) in source.components().iter().enumerate() {
        workspace.progress(
            Some(index as u64),
            None,
            Some(index as f64 / source.components().len() as f64),
        );
        workspace.check_cancelled()?;
        let raman = activities(&workspace, &component.vibrations, gradient)?;
        let cross_sections = scattering::run(
            &scratch,
            &component.vibrations.wavenumbers,
            &raman.activities,
            settings,
        )?;
        let probability = source.mixture().isotopologues()[index].probability;
        for (mode, (&wave, line)) in component
            .vibrations
            .wavenumbers
            .iter()
            .zip(&cross_sections.lines)
            .enumerate()
        {
            if let Some(line) = line {
                sticks.push(Stick {
                    isotopologue: index,
                    mode,
                    wavenumber_cm1: wave,
                    weighted: weight(*line, probability)?,
                });
            }
        }
        components.push(Component {
            raman,
            cross_sections,
        });
    }
    sticks.sort_unstable_by(|a, b| {
        a.wavenumber_cm1
            .total_cmp(&b.wavenumber_cm1)
            .then(a.isotopologue.cmp(&b.isotopologue))
            .then(a.mode.cmp(&b.mode))
    });
    workspace.progress(Some(source.components().len() as u64), None, Some(1.0));
    workspace.check_cancelled()?;
    Ok(Spectrum {
        source,
        gradient: gradient.to_vec(),
        settings,
        components,
        sticks,
        quote,
        _memory: retained,
    })
}

fn validate(atoms: usize, gradient: &[PolarizabilityGradient]) -> Result<()> {
    if gradient.len() != atoms {
        return Err(invalid(
            "require one Cartesian polarizability gradient per atom",
        ));
    }
    for tensor in gradient.iter().flatten() {
        let scale = tensor.iter().flatten().fold(1.0_f64, |s, v| s.max(v.abs()));
        if tensor.iter().flatten().any(|v| !v.is_finite())
            || (0..3).any(|i| (0..3).any(|j| (tensor[i][j] - tensor[j][i]).abs() > 1e-10 * scale))
        {
            return Err(invalid(
                "require finite symmetric static polarizability-gradient tensors",
            ));
        }
    }
    Ok(())
}

fn activities(
    ctx: &Ctx,
    modes: &vibrations::Vibrations,
    gradient: &[PolarizabilityGradient],
) -> Result<vibrations::Raman> {
    let count = modes.normal_modes.len();
    let mut result = vibrations::Raman {
        polarizability_derivatives: Vec::with_capacity(count),
        activities: Vec::with_capacity(count),
        depolarization_ratios: Vec::with_capacity(count),
        evaluations: 0,
    };
    for (&frequency, mode) in modes.wavenumbers.iter().zip(&modes.normal_modes) {
        ctx.check_cancelled()?;
        if frequency <= 0.0 {
            result.polarizability_derivatives.push(None);
            result.activities.push(None);
            result.depolarization_ratios.push(None);
            continue;
        }
        let mut derivative = [[0.; 3]; 3];
        for (i, row) in derivative.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = reduce::try_sum_in_order(
                    0.,
                    gradient.iter().zip(&mode.displacements).flat_map(|(g, d)| {
                        (0..3).map(move |axis| {
                            Ok::<_, QError>((0.5 * g[axis][i][j] + 0.5 * g[axis][j][i]) * d[axis])
                        })
                    }),
                )? / mode.reduced_mass.sqrt();
            }
        }
        let (activity, ratio) = vibrations::raman_invariants(&derivative)?;
        result.polarizability_derivatives.push(Some(derivative));
        result.activities.push(Some(activity));
        result.depolarization_ratios.push(ratio);
    }
    Ok(result)
}

fn weight(line: scattering::Line, probability: f64) -> Result<scattering::Line> {
    let channel = |c: scattering::Channel| -> Result<scattering::Channel> {
        let scale = |value: f64| -> Result<f64> {
            let weighted = value * probability;
            if !weighted.is_finite() || (value > 0.0 && weighted == 0.0) {
                return Err(QError::Numeric {
                    operation: "isotope_spectra::raman".into(),
                    message: "unrepresentable positive weighted Raman strength".into(),
                });
            }
            Ok(weighted)
        };
        Ok(scattering::Channel {
            scattered_energy: c.scattered_energy,
            power_bohr2_sr: scale(c.power_bohr2_sr)?,
            photon_bohr2_sr: scale(c.photon_bohr2_sr)?,
        })
    };
    Ok(scattering::Line {
        stokes: line.stokes.map(channel).transpose()?,
        anti_stokes: channel(line.anti_stokes)?,
    })
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "isotope_spectra.raman".into(),
        message: message.into(),
    }
}
