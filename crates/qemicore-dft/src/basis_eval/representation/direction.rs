//! Original chain rule over native Gaussian spatial derivatives.
use super::{Gaussian, invalid};
use crate::basis_eval::{HESSIAN_INDEX, evaluate_shell, hessian_shell};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash, units::Length};
use qemicore_mol::Point;
use qemicore_tensor::basis::{Basis, DirectionalBasis};

#[cfg(test)]
mod tests;

/// Borrowed reference and one center velocity per ordered shell. Exponents,
/// contraction coefficients, normalization and pure transforms remain fixed.
/// Shared-atom shells should receive the same velocity for nuclear motion;
/// independent shell motion is also well-defined. No atom-index inference.
/// Uses `dphi = grad(phi) dot (point_velocity - center_velocity)` and the
/// spatial Hessian for `d grad(phi)`. Per-shell fixed arrays and the existing
/// component/pure-transform scratch are used; no full Hessian table is built.
/// This borrowed adapter does not reserve memory or retain a construction context.
#[derive(Debug)]
pub struct GaussianDirection<'a, 'b> {
    reference: &'a Gaussian<'b>,
    centers: &'a [[Length; 3]],
}

impl<'a, 'b> GaussianDirection<'a, 'b> {
    /// Bind center velocities (Bohr per dimensionless path parameter).
    ///
    /// # Errors
    /// Refuses wrong shell count, nonfinite velocities and cancellation.
    pub fn new(ctx: &Ctx, reference: &'a Gaussian<'b>, centers: &'a [[Length; 3]]) -> Result<Self> {
        ctx.check_cancelled()?;
        if centers.len() != reference.basis.shells().len() {
            return Err(invalid(
                "one center velocity is required per Gaussian shell",
            ));
        }
        for chunk in centers.chunks(256) {
            ctx.check_cancelled()?;
            if chunk.iter().flatten().any(|x| !x.as_bohr().is_finite()) {
                return Err(invalid("Gaussian center velocities must be finite"));
            }
        }
        Ok(Self { reference, centers })
    }
}

impl Basis for GaussianDirection<'_, '_> {
    type Value = f64;
    fn dimension(&self) -> usize {
        self.reference.dimension()
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        self.reference.content_hash(ctx)
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        point: [Length; 3],
        values: &mut [f64],
        gradients: Option<&mut [f64]>,
    ) -> Result<()> {
        self.reference.evaluate_point(ctx, point, values, gradients)
    }
}

impl DirectionalBasis for GaussianDirection<'_, '_> {
    fn evaluate_direction(
        &self,
        ctx: &Ctx,
        point: [Length; 3],
        velocity: [Length; 3],
        values: &mut [f64],
        mut gradients: Option<&mut [f64]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        if values.len() != self.dimension()
            || gradients
                .as_ref()
                .is_some_and(|g| g.len() / 3 != self.dimension() || g.len() % 3 != 0)
        {
            return Err(invalid(
                "direction buffers must match the representation dimension",
            ));
        }
        if point
            .iter()
            .chain(&velocity)
            .any(|x| !x.as_bohr().is_finite())
        {
            return Err(invalid("sample position and velocity must be finite"));
        }
        let p = point.map(Length::as_bohr);
        let p = Point::bohr(p[0], p[1], p[2]);
        let velocity = velocity.map(Length::as_bohr);
        let mut offset = 0;
        for (shell, center) in self.reference.basis.shells().iter().zip(self.centers) {
            ctx.check_cancelled()?;
            let shift: [f64; 3] = std::array::from_fn(|a| velocity[a] - center[a].as_bohr());
            let mut v = [0.; 28];
            let mut g = [0.; 84];
            let n = evaluate_shell(shell, p, &mut v, Some(&mut g));
            for mu in 0..n {
                values[offset + mu] = dot([g[3 * mu], g[3 * mu + 1], g[3 * mu + 2]], shift);
            }
            if let Some(out) = gradients.as_deref_mut() {
                let mut h = [0.; 168];
                hessian_shell(shell, p, &mut h);
                for mu in 0..n {
                    for a in 0..3 {
                        out[3 * (offset + mu) + a] = dot(
                            std::array::from_fn(|b| h[6 * mu + HESSIAN_INDEX[a][b]]),
                            shift,
                        );
                    }
                }
            }
            offset += n;
        }
        if values.iter().any(|x| !x.is_finite())
            || gradients
                .as_ref()
                .is_some_and(|g| g.iter().any(|x| !x.is_finite()))
        {
            return Err(QError::Numeric {
                operation: "Gaussian directional sampling".into(),
                message: "nonfinite directional values or gradients".into(),
            });
        }
        ctx.check_cancelled()
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}
