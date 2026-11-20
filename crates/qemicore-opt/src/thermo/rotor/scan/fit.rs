use super::{Angle, Diagnostics, Energy, Potential, Result, Sample, Settings, finite};

pub(super) fn project(samples: &[Sample], settings: Settings) -> Result<Potential> {
    project_with(samples.len(), settings, |i| {
        (samples[i].angle, samples[i].relative_energy)
    })
}

// Shared energy-only projection. Relaxed scans must not manufacture a rigid
// Sample's inertia in order to reuse the same Fourier arithmetic.
pub(super) fn project_with(
    length: usize,
    settings: Settings,
    sample: impl Fn(usize) -> (Angle, Energy),
) -> Result<Potential> {
    let count = length as f64;
    let mut offset = 0.;
    let mut coefficients = vec![[Energy::hartree(0.); 2]; settings.harmonics];
    for j in 0..length {
        offset = finite(offset + sample(j).1.as_hartree() / count)?;
    }
    for (i, pair) in coefficients.iter_mut().enumerate() {
        if (i + 1) % settings.symmetry as usize != 0 {
            continue;
        }
        let mut a = 0.;
        let mut b = 0.;
        for j in 0..length {
            let (angle, energy) = sample(j);
            let (s, c) = ((i + 1) as f64 * angle.as_radians()).sin_cos();
            let energy = energy.as_hartree() / count;
            a = finite(a + energy * c)?;
            b = finite(b + energy * s)?;
        }
        *pair = [
            Energy::hartree(finite(2. * a)?),
            Energy::hartree(finite(2. * b)?),
        ];
    }
    Ok(Potential {
        offset: Energy::hartree(offset),
        coefficients,
    })
}

fn residual(samples: &[Sample], potential: &Potential) -> Result<Energy> {
    let mut largest: f64 = 0.;
    for sample in samples {
        let error = finite(
            potential.evaluate(sample.angle)?.as_hartree() - sample.relative_energy.as_hartree(),
        )?
        .abs();
        largest = largest.max(error);
    }
    Ok(Energy::hartree(largest))
}

pub(super) fn diagnose(
    training: &[Sample],
    midpoints: &[Sample],
    closure: Sample,
    potential: &Potential,
) -> Result<Diagnostics> {
    let reference = training[0].inertia_au;
    let mut minimum = reference;
    let mut maximum = reference;
    for sample in training
        .iter()
        .chain(midpoints)
        .chain(std::iter::once(&closure))
    {
        minimum = minimum.min(sample.inertia_au);
        maximum = maximum.max(sample.inertia_au);
    }
    Ok(Diagnostics {
        training_error: residual(training, potential)?,
        midpoint_error: residual(midpoints, potential)?,
        closure_error: Energy::hartree(closure.relative_energy.as_hartree().abs()),
        reference_inertia_au: reference,
        minimum_inertia_au: minimum,
        maximum_inertia_au: maximum,
        relative_inertia_span: finite((maximum - minimum) / reference)?,
    })
}
