//! Minimal independent coordinates after reference-frame point classification.
//!
//! The reviewed coordinate maps have exactly rank(A) nonzero columns. Their
//! corresponding rows form an identity matrix and have zero affine offsets.
//! Checking those integer identities proves that the selected representative
//! components are independent parameters, without a numerical rank decision.

use super::{Catalogue, Position, site};
use crate::{hall, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx};

/// Versioned reference-map parameter convention; no geometry fitting.
pub const METHOD: &str = "native-wyckoff-parameters/1";

/// One independent reference-coordinate parameter and its affine direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameter {
    /// Original reference-map parameter axis: 0=x, 1=y, 2=z.
    pub axis: usize,
    /// Integer column multiplying this parameter in the reference coordinate map.
    pub direction: [i32; 3],
    /// Selected representative's corresponding component, in [0,1).
    pub value: f64,
}

/// A classified point with precisely rank(A) independent parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameterization {
    assignment: site::Assignment,
    parameters: [Parameter; 3],
    count: usize,
    offset: [i32; 3],
    reconstructed: [f64; 3],
    residual: f64,
}

impl Parameterization {
    /// Full unchanged classification, including measured residuals and work.
    pub fn assignment(&self) -> &site::Assignment {
        &self.assignment
    }
    /// Minimal parameters in ascending original-axis order; empty for rank zero.
    pub fn parameters(&self) -> &[Parameter] {
        &self.parameters[..self.count]
    }
    /// Exact affine offset, with denominator 24, in the selected reference frame.
    pub fn offset_twenty_fourths(&self) -> [i32; 3] {
        self.offset
    }
    /// Unwrapped affine reconstruction b/24 + sum(direction * value).
    /// It represents the classified representative modulo integer lattice images.
    /// This diagnostic never replaces or snaps the input coordinate.
    pub fn reconstructed(&self) -> [f64; 3] {
        self.reconstructed
    }
    /// Largest componentwise reconstruction residual on the fractional torus.
    /// Measured at the supplied classification tolerance, not a certified bound.
    pub fn max_residual(&self) -> f64 {
        self.residual
    }
}

/// Classify a reference-frame point and extract its minimal independent coordinates.
///
/// Uses the existing point classifier and its whole-call work/tolerance policy.
/// Special parameter values are classified first, so the actual smaller position
/// determines the parameter count. The selected map must have exactly rank(A)
/// nonzero columns with an identity row minor and zero offsets on those axes.
/// These exact checks certify independence of the returned affine directions;
/// no approximate rank truncation or fitted geometry is substituted.
///
/// The representative convention is inherited from the classifier, not a unique
/// parameter choice across settings or equivalent coordinate frames. Output is
/// fixed-size, containing at most three parameters; all scratch belongs to the
/// unchanged classifier. Final-progress cancellation returns no output.
/// Native elementary algebra and existing license-reviewed data only; no new
/// external implementation, data, dependency or runtime is required.
///
/// # Errors
/// Propagates classification, work, admission and cancellation errors. Refuses
/// a reference map lacking the exact coordinate-selector structure or a failed
/// reconstruction at the original tolerance. No partial parameters are returned.
pub fn run(
    ctx: &Ctx,
    hall: &hall::Catalogue<'_>,
    catalogue: &Catalogue<'_>,
    hall_index: u16,
    fractional: [f64; 3],
    settings: site::Settings,
) -> Result<Parameterization> {
    ctx.check_cancelled()?;
    let child = ctx.child("wyckoff-parameters");
    let assignment = site::run(&child, hall, catalogue, hall_index, fractional, settings)?;
    let position = catalogue
        .setting(hall_index)?
        .iter()
        .find(|p| p.letter == assignment.letter)
        .ok_or_else(|| invalid("wyckoff.parameters", "classified reference is missing"))?;
    let mut parameters = [Parameter {
        axis: 0,
        direction: [0; 3],
        value: 0.,
    }; 3];
    let axes = selector(position)?;
    let mut count = 0;
    for (axis, &active) in axes.iter().enumerate() {
        child.check_cancelled()?;
        if active {
            parameters[count] = Parameter {
                axis,
                direction: position.coefficients.map(|row| row[axis]),
                value: assignment.representative[axis],
            };
            count += 1;
        }
    }
    let reconstructed = std::array::from_fn(|i| {
        parameters[..count]
            .iter()
            .fold(0., |sum, p| sum + f64::from(p.direction[i]) * p.value)
            + f64::from(position.translation_twenty_fourths[i]) / 24.
    });
    let residual = reconstructed
        .into_iter()
        .zip(assignment.representative)
        .map(|(a, b)| {
            let d = a - b;
            (d - d.round()).abs()
        })
        .fold(0., f64::max);
    if residual > settings.fractional_tolerance {
        return Err(invalid(
            "wyckoff.parameters",
            "affine reconstruction failed",
        ));
    }
    child.progress(Some(1), None, Some(1.));
    child.check_cancelled()?;
    Ok(Parameterization {
        assignment,
        parameters,
        count,
        offset: position.translation_twenty_fourths,
        reconstructed,
        residual,
    })
}

fn selector(p: &Position<'_>) -> Result<[bool; 3]> {
    let axes = std::array::from_fn(|j| p.coefficients.iter().any(|row| row[j] != 0));
    if axes.iter().filter(|&&active| active).count() != usize::from(p.rank) {
        return Err(invalid(
            "wyckoff.parameters",
            "nonminimal coordinate columns",
        ));
    }
    for (i, &active) in axes.iter().enumerate() {
        if active
            && (p.translation_twenty_fourths[i] != 0
                || p.coefficients[i] != std::array::from_fn(|j| i32::from(i == j)))
        {
            return Err(invalid("wyckoff.parameters", "missing exact selector rows"));
        }
    }
    Ok(axes)
}

#[cfg(test)]
mod tests;
