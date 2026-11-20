use super::{Coordinates, OUTPUT_BYTES, invalid, numeric};
use crate::rfo::{displace, norm};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

/// Controls for iterative internal-to-Cartesian back-transformation.
#[derive(Debug, Clone, Copy)]
pub struct BackTransformSettings {
    /// Maximum absolute primitive residual, in Bohr or radians (default 1e-9).
    pub tolerance: f64,
    /// Accepted correction ceiling (default 50; allowed 1..=200).
    pub max_iterations: usize,
    /// Maximum Euclidean Cartesian correction norm in Bohr (default 0.3).
    pub max_step: f64,
}

impl Default for BackTransformSettings {
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            max_iterations: 50,
            max_step: 0.3,
        }
    }
}

impl BackTransformSettings {
    fn validate(self) -> Result<()> {
        if !self.tolerance.is_finite()
            || self.tolerance <= 0.
            || !self.max_step.is_finite()
            || self.max_step <= 0.
            || self.max_iterations == 0
            || self.max_iterations > 200
        {
            return Err(invalid(
                "back-transformation requires positive finite controls and 1..=200 iterations",
            ));
        }
        Ok(())
    }
}

/// A successfully attained target. Failure returns an error, never a result
/// whose small projected residual hides a large redundant residual.
#[derive(Debug)]
pub struct BackTransform<'a> {
    /// New geometry, retaining charge, multiplicity, atom order and elements.
    pub molecule: Molecule,
    /// Actual final coordinates, not the requested coordinates copied back.
    pub values: Vec<f64>,
    /// Number of accepted Cartesian corrections.
    pub iterations: usize,
    /// Maximum absolute full (wrapped for torsions) residual, Bohr/radians.
    pub max_residual: f64,
    /// Fixed rank throughout the solve, including the final geometry.
    pub rank: usize,
    _storage: Reservation<'a>,
}

impl Coordinates {
    /// Attain an absolute coordinate target using damped `B⁺ (target - q)`
    /// corrections, rebuilding the Wilson matrix at every accepted geometry.
    /// At most 16 backtracks per correction reduce the full squared residual.
    /// Torsions use the nearest periodic image, so targets do not encode an
    /// intended number of complete revolutions.
    ///
    /// The start is not mutated. Redundancy is allowed; incompatible targets,
    /// rank switches and stalled solves are refused. A deficient set may attain
    /// its targets but this does not certify a complete optimization coordinate
    /// system. This API neither evaluates energy nor chooses an RFO step.
    ///
    /// # Errors
    /// Invalid settings/targets/geometry, cancellation, insufficient memory,
    /// rank changes, unsuccessful backtracking or exhausted corrections.
    pub fn back_transform<'a>(
        &self,
        ctx: &'a Ctx,
        start: &Molecule,
        target: &[f64],
        settings: BackTransformSettings,
    ) -> Result<BackTransform<'a>> {
        ctx.check_cancelled()?;
        settings.validate()?;
        if target.len() != self.primitives.len() {
            return Err(invalid("target must contain one value per primitive"));
        }
        for (p, &t) in self.primitives.iter().zip(target) {
            p.validate_target(t)?;
        }
        self.validate_molecule(start)?;
        let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
        let mut molecule = start.clone();
        let mut initial_rank = None;
        for iteration in 0..=settings.max_iterations {
            ctx.check_cancelled()?;
            let frame = self.linearize(ctx, &molecule)?;
            if initial_rank.is_some_and(|r| r != frame.rank()) {
                return Err(numeric("Wilson rank changed during back-transformation"));
            }
            initial_rank = Some(frame.rank());
            let residual = self.residual(target, frame.values())?;
            let max_residual = residual.iter().map(|v| v.abs()).fold(0., f64::max);
            if max_residual <= settings.tolerance {
                return Ok(BackTransform {
                    molecule,
                    values: frame.values().to_vec(),
                    iterations: iteration,
                    max_residual,
                    rank: frame.rank(),
                    _storage: storage,
                });
            }
            if iteration == settings.max_iterations {
                break;
            }
            let mut correction = frame.cartesian_step(&residual)?;
            let length = norm(&correction);
            if !length.is_finite() {
                return Err(numeric("nonfinite Cartesian correction norm"));
            }
            if length > settings.max_step {
                for v in &mut correction {
                    *v *= settings.max_step / length;
                }
            }
            let score = norm(&residual);
            let mut accepted = None;
            for _ in 0..16 {
                ctx.check_cancelled()?;
                let trial = displace(&molecule, &correction)?;
                match self.values(ctx, &trial) {
                    Ok(values) => {
                        if norm(&self.residual(target, &values)?) < score {
                            accepted = Some(trial);
                            break;
                        }
                    }
                    Err(QError::InvalidInput { .. }) => {} // Singular trial: shorten, never accept.
                    Err(error) => return Err(error),
                }
                for v in &mut correction {
                    *v *= 0.5;
                }
            }
            molecule = accepted.ok_or_else(|| {
                numeric("back-transformation stalled; full target residual remains nonzero")
            })?;
        }
        Err(numeric(
            "back-transformation exhausted its correction budget",
        ))
    }

    fn residual(&self, target: &[f64], values: &[f64]) -> Result<Vec<f64>> {
        let out: Vec<f64> = self
            .primitives
            .iter()
            .zip(target)
            .zip(values)
            .map(|((p, &t), &v)| p.difference(t, v))
            .collect();
        if out.iter().all(|v| v.is_finite()) {
            Ok(out)
        } else {
            Err(numeric("nonfinite target residual"))
        }
    }
}
