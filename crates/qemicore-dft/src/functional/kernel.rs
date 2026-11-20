//! Analytic pointwise semilocal XC response, without grid or SCF dependencies.
//!
//! These actions are derivatives with respect to the two spin densities and
//! three gradient invariants. They are building blocks for an AO XC kernel,
//! not a coupled-perturbed Kohn–Sham solver by themselves.

use qemicore_common::{QError, Result};
use qemicore_tensor::dual::Dual;

use super::{DENSITY_CUTOFF, Density, Value};

/// Reference semilocal coefficients and their directional derivatives.
///
/// `potential` includes the continuous zero-gradient limit of the sigma
/// coefficients. Existing ordinary SCF evaluation can return zero coefficients
/// at exactly zero gradient because they multiply a zero vector there. Response
/// needs the nonzero limiting coefficient multiplying the *change* in that
/// vector, so it must use this reference potential.
///
/// `change.e` is the first energy-density derivative; the other `change` fields
/// are the potential derivative (the energy-density Hessian times a direction
/// in the smooth, unscreened regime).
/// The ordinary density/gradient cutoffs and PBE endpoint screening conventions
/// are retained piecewise; no differentiability across a screening boundary is
/// claimed. At a zero spin density only zero density variation is admitted;
/// invariant directions remain available (a nodal gradient can change even
/// when the density's first variation is zero).
/// All quantities are in atomic units. No exact-exchange, grid-motion or basis
/// response is included, and no numerical finite differences are used.
#[derive(Debug, Clone, Copy, Default)]
pub struct LinearizedValue {
    /// Semilocal potential with the physical zero-gradient coefficients.
    pub potential: Value,
    /// Change along the supplied direction, with the same field order.
    pub change: Value,
}

pub(super) fn fields<T: Copy>(v: &Value<T>) -> [T; 6] {
    [
        v.e,
        v.v_rho_alpha,
        v.v_rho_beta,
        v.v_sigma_aa,
        v.v_sigma_ab,
        v.v_sigma_bb,
    ]
}

fn value(x: [f64; 6]) -> Value {
    Value {
        e: x[0],
        v_rho_alpha: x[1],
        v_rho_beta: x[2],
        v_sigma_aa: x[3],
        v_sigma_ab: x[4],
        v_sigma_bb: x[5],
    }
}

pub(super) fn scale_kernel<T: super::dual::DensityScalar>(
    v: Value<T>,
    coefficient: f64,
) -> Value<T> {
    let c = T::from_f64(coefficient);
    Value {
        e: v.e * c,
        v_rho_alpha: v.v_rho_alpha * c,
        v_rho_beta: v.v_rho_beta * c,
        v_sigma_aa: v.v_sigma_aa * c,
        v_sigma_ab: v.v_sigma_ab * c,
        v_sigma_bb: v.v_sigma_bb * c,
    }
}

pub(super) fn validate(d: &Density, direction: &Density) -> Result<()> {
    let components = |d: &Density| [d.rho_alpha, d.rho_beta, d.sigma_aa, d.sigma_ab, d.sigma_bb];
    if components(d)
        .iter()
        .chain(components(direction).iter())
        .any(|x| !x.is_finite())
        || !d.total().is_finite()
    {
        return Err(QError::InvalidInput {
            field: "xc.kernel.density".into(),
            message: "reference and direction must be finite".into(),
        });
    }
    let bound = d.sigma_aa.sqrt() * d.sigma_bb.sqrt();
    if d.rho_alpha < 0.0
        || d.rho_beta < 0.0
        || d.sigma_aa < 0.0
        || d.sigma_bb < 0.0
        || d.sigma_ab.abs() > bound * (1.0 + 64.0 * f64::EPSILON)
        || d.sigma_aa + 2.0 * d.sigma_ab + d.sigma_bb < 0.0
    {
        return Err(QError::InvalidInput { field:"xc.kernel.density".into(), message:"nonnegative spin densities and a positive-semidefinite gradient Gram matrix are required".into() });
    }
    for (rho, sigma, delta_rho) in [
        (d.rho_alpha, d.sigma_aa, direction.rho_alpha),
        (d.rho_beta, d.sigma_bb, direction.rho_beta),
    ] {
        if rho == 0.0 {
            if sigma != 0.0 || d.sigma_ab != 0.0 {
                return Err(QError::InvalidInput {
                    field: "xc.kernel.density".into(),
                    message: "an empty spin channel must have zero gradient invariants".into(),
                });
            }
            if d.total() >= DENSITY_CUTOFF && delta_rho != 0.0 {
                return Err(QError::Unsupported {
                    what: "XC kernel direction changing a zero spin density".into(),
                    hint: Some("use a zero density variation in that spin channel".into()),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn evaluate(
    density: &Density,
    direction: &Density,
    evaluate: impl FnOnce(&Density<Dual>) -> Value<Dual>,
) -> Result<LinearizedValue> {
    validate(density, direction)?;
    let pair = |value, derivative| Dual { value, derivative };
    let point = Density {
        rho_alpha: pair(density.rho_alpha, direction.rho_alpha),
        rho_beta: pair(density.rho_beta, direction.rho_beta),
        sigma_aa: pair(density.sigma_aa, direction.sigma_aa),
        sigma_ab: pair(density.sigma_ab, direction.sigma_ab),
        sigma_bb: pair(density.sigma_bb, direction.sigma_bb),
    };
    let output = fields(&evaluate(&point));
    checked(LinearizedValue {
        potential: value(output.map(|x| x.value)),
        change: value(output.map(|x| x.derivative)),
    })
}

pub(super) fn checked(output: LinearizedValue) -> Result<LinearizedValue> {
    if fields(&output.potential)
        .iter()
        .chain(fields(&output.change).iter())
        .any(|x| !x.is_finite())
    {
        return Err(QError::Numeric {
            operation: "xc.kernel".into(),
            message: "non-finite XC coefficient or directional derivative".into(),
        });
    }
    Ok(output)
}

impl LinearizedValue {
    pub(super) fn scaled(self, coefficient: f64) -> Self {
        Self {
            potential: value(fields(&self.potential).map(|x| x * coefficient)),
            change: value(fields(&self.change).map(|x| x * coefficient)),
        }
    }

    pub(super) fn plus(self, rhs: Self) -> Self {
        Self {
            potential: self.potential.plus(rhs.potential),
            change: self.change.plus(rhs.change),
        }
    }
}
