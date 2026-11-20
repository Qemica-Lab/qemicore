//! Static first dipole hyperpolarizability by native finite-field callbacks.
//!
//! The convention is `β_ijk = ∂²μ_i/∂F_j∂F_k = −∂³E/∂F_i∂F_j∂F_k`:
//! `E(F) = E(0) − μ_i F_i − α_ij F_i F_j/2 − β_ijk F_i F_j F_k/6 + …`.
//! See Chen, Liu and Yan (2020), Eq. (8a), <https://arxiv.org/abs/2002.03170>.
//! This is a static, fixed-geometry electronic response, not a frequency-
//! dependent or vibrational contribution. No traceless projection applies.

use qemicore_common::{QError, Result, ctx::Ctx};

/// A starting step in atomic units, not a claim of numerical convergence.
pub const DEFAULT_FIELD: f64 = 2e-3;

/// Static first hyperpolarizability and the stencil's symmetry diagnostic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hyperpolarizability {
    /// Fully permutation-symmetrized `β_ijk` in `e³ a₀³ / E_h²`, axes x, y, z.
    pub tensor_au: [[[f64; 3]; 3]; 3],
    /// Positive Cartesian field component used in the stencil, in atomic units.
    pub field: f64,
    /// Maximum spread between permutations before averaging, in tensor units.
    /// Not an error bound: symmetric truncation and SCF errors can survive it.
    pub asymmetry: f64,
}

/// Compute `β` using 19 dipoles: zero, six axial fields and twelve mixed fields.
///
/// Diagonal field derivatives use `(μ(+h) − 2μ(0) + μ(−h))/h²`; mixed ones
/// use `(μ(++) − μ(+-) − μ(-+) + μ(--))/(4h²)`. Both truncate at `O(h²)`.
/// Geometry, charge, origin and electronic branch must remain fixed. The
/// callback must return converged dipoles; this routine cannot detect root
/// switching. Dipole noise is amplified as `1/h²`. Repeat at different fields
/// and tighter electronic convergence before interpreting digits; neither the
/// default step nor a small permutation spread certifies accuracy.
///
/// Only fixed-size stack arrays are allocated here. Callback allocations and
/// their admission remain the callback's responsibility.
///
/// # Errors
/// Refuses non-positive, non-finite or numerically unusable fields, propagates
/// callback failures and cancellation, and refuses non-finite dipoles/results.
#[expect(
    clippy::needless_range_loop,
    reason = "explicit Cartesian tensor indices"
)]
pub fn finite_field(
    ctx: &Ctx,
    field: f64,
    dipole_at: &dyn Fn([f64; 3]) -> Result<[f64; 3]>,
) -> Result<Hyperpolarizability> {
    ctx.check_cancelled()?;
    validate_field(field)?;
    let h2 = field * field;
    let evaluate = |f| {
        ctx.check_cancelled()?;
        let mu = dipole_at(f)?;
        ctx.check_cancelled()?;
        if mu.iter().any(|v| !v.is_finite()) {
            return Err(numeric("the field callback returned a non-finite dipole"));
        }
        Ok(mu)
    };
    let zero = evaluate([0.0; 3])?;
    let mut raw = [[[0.0; 3]; 3]; 3];
    for j in 0..3 {
        let mut f = [0.0; 3];
        f[j] = field;
        let plus = evaluate(f)?;
        f[j] = -field;
        let minus = evaluate(f)?;
        for i in 0..3 {
            raw[i][j][j] = ((plus[i] - zero[i]) + (minus[i] - zero[i])) / h2;
        }
        for k in (j + 1)..3 {
            f[j] = field;
            f[k] = field;
            let pp = evaluate(f)?;
            f[k] = -field;
            let pm = evaluate(f)?;
            f[j] = -field;
            f[k] = field;
            let mp = evaluate(f)?;
            f[k] = -field;
            let mm = evaluate(f)?;
            for i in 0..3 {
                let value = ((pp[i] - pm[i]) - (mp[i] - mm[i])) / (4.0 * h2);
                raw[i][j][k] = value;
                raw[i][k][j] = value;
            }
            f[k] = 0.0;
        }
    }
    if raw.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return Err(numeric("non-finite second dipole difference"));
    }
    let mut tensor_au = [[[0.0; 3]; 3]; 3];
    let mut asymmetry = 0.0_f64;
    for i in 0..3 {
        for j in i..3 {
            for k in j..3 {
                // The last two indices already agree exactly. Averaging these
                // three values equals the six-permutation average, including
                // repeated indices. Assign once for bitwise permutation equality.
                let values = [raw[i][j][k], raw[j][i][k], raw[k][i][j]];
                let average = values.iter().map(|v| v / 3.0).sum::<f64>();
                let low = values.iter().copied().fold(f64::INFINITY, f64::min);
                let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                asymmetry = asymmetry.max(high - low);
                for [a, b, c] in [
                    [i, j, k],
                    [i, k, j],
                    [j, i, k],
                    [j, k, i],
                    [k, i, j],
                    [k, j, i],
                ] {
                    tensor_au[a][b][c] = average;
                }
            }
        }
    }
    if !asymmetry.is_finite() || tensor_au.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return Err(numeric("non-finite permutation average or spread"));
    }
    Ok(Hyperpolarizability {
        tensor_au,
        field,
        asymmetry,
    })
}

/// Check the stencil denominators before any expensive field calculation.
///
/// # Errors
/// Returns `INVALID_INPUT` for non-positive/non-finite steps or denominator
/// underflow/overflow (including an unrepresentable reciprocal).
pub fn validate_field(field: f64) -> Result<()> {
    let h2 = field * field;
    if !field.is_finite() || field <= 0.0 || !(4.0 * h2).is_finite() || !h2.recip().is_finite() {
        return Err(QError::InvalidInput {
            field: "engine.field".into(),
            message: "hyperpolarizability requires a positive finite field with representable squared denominators and reciprocals".into(),
        });
    }
    Ok(())
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "finite-field hyperpolarizability".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn quadratic_dipole_pins_all_components_and_nineteen_unique_fields() {
        let fields = RefCell::new(Vec::new());
        // E = −(v·F)^3/6 plus constant, linear and quadratic terms.
        let v = [1.0, -2.0, 3.0];
        let result = finite_field(&Ctx::new(), 0.125, &|f| {
            fields.borrow_mut().push(f);
            let dot = v.iter().zip(f).map(|(a, b)| a * b).sum::<f64>();
            Ok(std::array::from_fn(|i| 4.0 + f[i] + 0.5 * v[i] * dot * dot))
        })
        .unwrap();
        let fields = fields.into_inner();
        assert_eq!(fields.len(), 19);
        for (n, f) in fields.iter().enumerate() {
            assert!(!fields[..n].contains(f));
        }
        for (i, plane) in result.tensor_au.iter().enumerate() {
            for (j, row) in plane.iter().enumerate() {
                for (k, value) in row.iter().enumerate() {
                    assert!((value - v[i] * v[j] * v[k]).abs() < 1e-12);
                    assert_eq!(value.to_bits(), result.tensor_au[k][i][j].to_bits());
                }
            }
        }
        assert!(result.asymmetry < 1e-12);
    }

    #[test]
    fn permutation_spread_is_measured_before_symmetrization() {
        let r = finite_field(&Ctx::new(), 0.125, &|f| {
            Ok([f[1] * f[2], 2.0 * f[0] * f[2], 6.0 * f[0] * f[1]])
        })
        .unwrap();
        assert!((r.asymmetry - 5.0).abs() < 1e-12);
        assert!((r.tensor_au[0][1][2] - 3.0).abs() < 1e-12);
        let repeated = finite_field(&Ctx::new(), 0.125, &|f| {
            Ok([f[0] * f[1], 3.0 * f[0] * f[0], 0.0])
        })
        .unwrap();
        assert!((repeated.tensor_au[0][0][1] - 8.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn quartic_dipole_truncation_scales_quadratically() {
        let model = |f: [f64; 3]| Ok([f[0].powi(4), 0.0, 0.0]);
        let coarse = finite_field(&Ctx::new(), 0.1, &model).unwrap();
        let fine = finite_field(&Ctx::new(), 0.05, &model).unwrap();
        assert!((coarse.tensor_au[0][0][0] / fine.tensor_au[0][0][0] - 4.0).abs() < 1e-12);
        assert_eq!(coarse.asymmetry.to_bits(), 0.0_f64.to_bits()); // zero spread is not zero truncation
    }

    #[test]
    fn refuses_bad_fields_callbacks_overflow_and_cancellation() {
        for h in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-200, 1e200] {
            assert_eq!(
                finite_field(&Ctx::new(), h, &|_| panic!("must validate first"))
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        assert_eq!(
            finite_field(&Ctx::new(), DEFAULT_FIELD, &|_| Ok([f64::NAN; 3]))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            finite_field(&Ctx::new(), DEFAULT_FIELD, &|f| Ok([if f
                .iter()
                .all(|v| v.to_bits() == 0.0_f64.to_bits())
            {
                -f64::MAX
            } else {
                f64::MAX
            }; 3]))
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
        assert_eq!(
            finite_field(&Ctx::new(), DEFAULT_FIELD, &|_| Err(QError::InvalidInput {
                field: "callback".into(),
                message: "failed".into()
            }))
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            finite_field(&ctx, DEFAULT_FIELD, &|_| panic!("cancel first"))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let ctx = Ctx::new();
        assert_eq!(
            finite_field(&ctx, DEFAULT_FIELD, &|_| {
                ctx.cancel_token().cancel();
                Ok([0.0; 3])
            })
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
    }
}
