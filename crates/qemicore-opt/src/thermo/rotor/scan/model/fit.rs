use super::{
    Angle, Ctx, Diagnostics, Energy, Model, Potential, Result, Settings, finite, invalid, variable,
};
use std::f64::consts::TAU;

pub(super) fn evaluate(inertia: variable::Inertia<'_>, angle: Angle) -> Result<f64> {
    let theta = angle.as_radians();
    if !theta.is_finite() || theta.abs() > TAU {
        return Err(invalid(
            "inertia evaluation angle must be finite within one turn",
        ));
    }
    let mut value = inertia.mean;
    for (i, &[a, b]) in inertia.coefficients.iter().enumerate() {
        let (s, c) = ((i + 1) as f64 * theta).sin_cos();
        value = finite(value + a * c + b * s)?;
    }
    Ok(value)
}

// This scalar fit deliberately does not cast inertia into an Energy. Both
// physical channels share a Fourier basis, not units or tolerance semantics.
pub(super) fn build(
    ctx: &Ctx,
    settings: Settings,
    scan: super::super::Settings,
    reference_energy: Energy,
    potential: Potential,
    training: impl Fn(usize) -> f64,
    midpoints: impl Fn(usize) -> f64,
    closure: f64,
) -> Result<Model> {
    let n = scan.points;
    let reference = positive(training(0))?;
    let samples = (0..n)
        .map(|i| finite(positive(training(i))? / reference))
        .collect::<Result<Vec<_>>>()?;
    let mean = samples
        .iter()
        .try_fold(0., |sum, x| finite(sum + x / n as f64))?;
    let mut coefficients = vec![[0.; 2]; settings.harmonics];
    for (i, pair) in coefficients.iter_mut().enumerate() {
        ctx.check_cancelled()?;
        if !(i + 1).is_multiple_of(scan.symmetry as usize) {
            continue;
        }
        for (j, x) in samples.iter().enumerate() {
            let (s, c) = ((i + 1) as f64 * TAU * j as f64 / n as f64).sin_cos();
            pair[0] = finite(pair[0] + x / n as f64 * c)?;
            pair[1] = finite(pair[1] + x / n as f64 * s)?;
        }
        *pair = [
            finite(2. * pair[0] * reference)?,
            finite(2. * pair[1] * reference)?,
        ];
    }
    let mean = finite(mean * reference)?;
    let inertia = variable::Inertia {
        mean,
        coefficients: &coefficients,
    };
    let training_error = residual(inertia, n, 0., reference, training)?;
    let midpoint_error = residual(inertia, n, 0.5, reference, midpoints)?;
    let full_turn_error =
        finite((evaluate(inertia, Angle::radians(TAU))? - positive(closure)?) / reference)?.abs();
    let closure_error = finite((closure - reference) / reference)?.abs();
    let radius = coefficients
        .iter()
        .try_fold(0., |sum, &[a, b]| finite(sum + a.hypot(b)))?;
    let envelope = variable::Bounds {
        lower: finite(mean - radius)?,
        upper: finite(mean + radius)?,
    };
    let envelope_accepted =
        envelope.lower > 0. && envelope.lower / envelope.upper > variable::MIN_ENVELOPE_RATIO;
    let fit_accepted = [
        training_error,
        midpoint_error,
        full_turn_error,
        closure_error,
    ]
    .iter()
    .all(|x| *x <= settings.relative_tolerance);
    Ok(Model {
        settings,
        symmetry: scan.symmetry,
        reference_energy,
        potential,
        mean,
        coefficients,
        diagnostics: Diagnostics {
            reference_inertia_au: reference,
            training_error,
            midpoint_error,
            full_turn_error,
            closure_error,
            envelope,
            fit_accepted,
            envelope_accepted,
        },
    })
}

fn positive(value: f64) -> Result<f64> {
    if !value.is_finite() || value <= 0. {
        Err(invalid("expected finite positive sampled inertia"))
    } else {
        Ok(value)
    }
}

fn residual(
    inertia: variable::Inertia<'_>,
    points: usize,
    shift: f64,
    reference: f64,
    sample: impl Fn(usize) -> f64,
) -> Result<f64> {
    let mut largest: f64 = 0.;
    for i in 0..points {
        let angle = Angle::radians(TAU * (i as f64 + shift) / points as f64);
        let error = finite((evaluate(inertia, angle)? - positive(sample(i))?) / reference)?.abs();
        largest = largest.max(error);
    }
    Ok(largest)
}
