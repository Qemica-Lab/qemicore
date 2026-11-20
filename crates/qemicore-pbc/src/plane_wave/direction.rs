//! Original reciprocal-inverse and volume-normalization product rule.
use super::{PlaneWaves, invalid};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash, units::Length};
use qemicore_tensor::{
    basis::{Basis, DirectionalBasis},
    complex::Complex,
};

/// Cell direction at fixed selected integer modes, Gamma point and mode order.
/// Does not differentiate cutoff selection, FFT dimensions or rank crossings.
/// Point velocities specify Cartesian motion independently of the cell.
/// Differentiates `exp(i G.r)/sqrt(abs(det A))`: `dphi/phi` has real part
/// `-d(log volume)/2` and imaginary part `dG.r + G.dr`. This borrowed adapter
/// allocates no tables, reserves no memory and retains no construction context.
#[derive(Debug)]
pub struct PlaneWaveDirection<'a, 'b> {
    reference: &'a PlaneWaves<'b>,
    cell: [[f64; 3]; 3],
    dual: [[f64; 3]; 3],
    volume_rate: f64,
}

impl<'a, 'b> PlaneWaveDirection<'a, 'b> {
    /// Bind ordered lattice-vector velocities in Bohr per dimensionless parameter.
    /// Both cell handednesses are supported; normalization uses absolute volume.
    ///
    /// # Errors
    /// Refuses nonfinite velocities, unrepresentable volume rate or cancellation.
    pub fn new(ctx: &Ctx, reference: &'a PlaneWaves<'b>, cell: [[Length; 3]; 3]) -> Result<Self> {
        ctx.check_cancelled()?;
        let cell = cell.map(|v| v.map(Length::as_bohr));
        if cell.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("cell velocities must be finite"));
        }
        let dual = reference
            .lattice
            .reciprocal_vectors()
            .map(|v| v.map(|x| x / std::f64::consts::TAU));
        let volume_rate = (dot(dual[0], cell[0]) + dot(dual[1], cell[1])) + dot(dual[2], cell[2]);
        if !volume_rate.is_finite() {
            return Err(numeric());
        }
        Ok(Self {
            reference,
            cell,
            dual,
            volume_rate,
        })
    }
}

impl Basis for PlaneWaveDirection<'_, '_> {
    type Value = Complex;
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
        values: &mut [Complex],
        gradients: Option<&mut [Complex]>,
    ) -> Result<()> {
        self.reference.evaluate_point(ctx, point, values, gradients)
    }
}

impl DirectionalBasis for PlaneWaveDirection<'_, '_> {
    fn evaluate_direction(
        &self,
        ctx: &Ctx,
        point: [Length; 3],
        velocity: [Length; 3],
        values: &mut [Complex],
        mut gradients: Option<&mut [Complex]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        if velocity.iter().any(|x| !x.as_bohr().is_finite()) {
            return Err(invalid("point velocity must be finite"));
        }
        // Reuse the exact reference wave arithmetic, guards and buffer checks.
        self.reference
            .evaluate_point(ctx, point, values, gradients.as_deref_mut())?;
        let point = point.map(Length::as_bohr);
        let velocity = velocity.map(Length::as_bohr);
        for (mu, (&g, value)) in self
            .reference
            .vectors
            .iter()
            .zip(values.iter_mut())
            .enumerate()
        {
            if mu % 256 == 0 {
                ctx.check_cancelled()?;
            }
            // A B^T = 2pi I => dG = -sum_i dual_i (dA_i dot G).
            let covariant = self.cell.map(|a| dot(a, g));
            let dg: [f64; 3] = std::array::from_fn(|a| -dot(self.dual.map(|v| v[a]), covariant));
            let phase_rate = dot(dg, point) + dot(g, velocity);
            let wave = *value;
            *value = wave * Complex::new(-0.5 * self.volume_rate, phase_rate);
            if let Some(out) = gradients.as_deref_mut() {
                for a in 0..3 {
                    out[3 * mu + a] =
                        Complex::new(0., dg[a]) * wave + Complex::new(0., g[a]) * *value;
                }
            }
        }
        if values.iter().any(|x| !finite(*x))
            || gradients
                .as_ref()
                .is_some_and(|g| g.iter().any(|x| !finite(*x)))
        {
            return Err(numeric());
        }
        ctx.check_cancelled()
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}
fn finite(v: Complex) -> bool {
    v.re.is_finite() && v.im.is_finite()
}
fn numeric() -> QError {
    QError::Numeric {
        operation: "plane-wave directional sampling".into(),
        message: "nonfinite directional values or gradients".into(),
    }
}
