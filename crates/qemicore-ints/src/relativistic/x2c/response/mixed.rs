//! Mixed derivatives of P²=P, [D,P]=0 and the existing polar X2C lift.
use super::{Reference, congruence, invalid, numeric, root_pair, scale, symmetric};
use qemicore_common::{Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, HyperDual},
    workspace::Reservation,
};

mod jet;
use jet::Jet;

/// Peak mixed-response workspace, excluding the live reference.
/// Covers four-channel 256-square projector work, all matrix temporaries and
/// four retained 128-square hyperdual outputs. Retained output is 4 MiB.
pub const MIXED_BYTES: u64 = 132 << 20;
pub(super) const OUTPUT_BYTES: u64 = 4 << 20;

/// Analytic value, two first directions and their mixed derivative.
/// Hyperdual channels use ordinary derivatives, not Taylor coefficients.
#[derive(Debug)]
pub struct MixedDirection<'ctx> {
    /// Two-component one-electron core in the original supplied AO basis.
    pub hcore: Matrix<HyperDual>,
    /// Supplied overlap and all three input derivative channels.
    pub overlap: Matrix<HyperDual>,
    /// Large-component coefficient lift, including both orders of response.
    pub large_component: Matrix<HyperDual>,
    /// Small RKB coefficient lift, including both orders of response.
    pub small_component: Matrix<HyperDual>,
    /// Scaled lifted-metric defects for first, second and mixed channels.
    /// Numerical diagnostics, not physical error bounds.
    pub metric_residuals: [f64; 3],
    _memory: Reservation<'ctx>,
}

impl Reference<'_> {
    /// Differentiate along two supplied `(S,T,V,W)` directions and a mixed
    /// input curvature. Use four zero matrices for an affine input map.
    ///
    /// Only cross-electronic/positronic gaps are divided. Internal branch
    /// degeneracy is permitted. No displaced evaluation or SCF relaxation is
    /// performed; this is not a relaxed many-electron Hessian.
    ///
    /// # Errors
    /// Refuses malformed/asymmetric/nonfinite directions, unresolved branch or
    /// metric equations, nonfinite arithmetic, cancellation or insufficient
    /// workspace. Output retains 4 MiB until drop, separately from the reference.
    pub fn mixed<'a>(
        &self,
        ctx: &'a Ctx,
        first: [&Matrix<f64>; 4],
        second: [&Matrix<f64>; 4],
        mixed: [&Matrix<f64>; 4],
    ) -> Result<MixedDirection<'a>> {
        ctx.check_cancelled()?;
        for m in first.into_iter().chain(second).chain(mixed) {
            if m.rows() != self.s.rows()
                || m.cols() != self.s.cols()
                || !m.all_finite()
                || !m.is_symmetric(1e-12 * m.max_abs())
            {
                return Err(invalid(
                    "X2C mixed response requires matching finite symmetric directions",
                ));
            }
        }
        ctx.memory().check(MIXED_BYTES)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let _scratch = Reservation::new(ctx, MIXED_BYTES - OUTPUT_BYTES)?;
        let stage = ctx.stage("x2c/mixed-response");
        ctx.check_cancelled()?;
        let [s, t, v, lower] = self.input_jets(first, second, mixed)?;
        let (r, xr) = self.mixed_lifts(ctx, &s, &t, &v, &lower)?;
        let cross = r.transpose().mul(&t)?.mul(&xr)?;
        let h = r
            .transpose()
            .mul(&v)?
            .mul(&r)?
            .add(&cross)?
            .add(&cross.transpose())?
            .add(&xr.transpose().mul(&lower)?.mul(&xr)?)?;
        let metric = r.transpose().mul(&s)?.mul(&r)?.add(
            &xr.transpose()
                .mul(&t)?
                .mul(&xr)?
                .scaled(1. / (2. * SPEED_OF_LIGHT_AU.powi(2))),
        )?;
        let mut residuals = [0.; 3];
        for (k, residual) in residuals.iter_mut().enumerate() {
            let error = congruence(&self.si, &metric.0[k + 1].axpy(-1., &s.0[k + 1])?)?;
            let normalization = congruence(&self.si, &s.0[k + 1])?;
            *residual = error.max_abs() / normalization.max_abs().max(1.);
            if !normalization.all_finite()
                || !error.all_finite()
                || !residual.is_finite()
                || *residual > 1e-7
            {
                return Err(numeric("mixed X2C metric residual exceeds 1e-7"));
            }
        }
        let result = MixedDirection {
            hcore: h.output(&self.h.hcore, true)?,
            overlap: Jet([
                self.s.clone(),
                first[0].clone(),
                second[0].clone(),
                mixed[0].clone(),
            ])
            .output(&self.s, false)?,
            large_component: r.output(&self.h.renormalization, false)?,
            small_component: xr
                .output(&self.h.decoupling.matmul(&self.h.renormalization)?, false)?,
            metric_residuals: residuals,
            _memory: memory,
        };
        drop(stage);
        ctx.check_cancelled()?;
        Ok(result)
    }

    fn input_jets(
        &self,
        a: [&Matrix<f64>; 4],
        b: [&Matrix<f64>; 4],
        ab: [&Matrix<f64>; 4],
    ) -> Result<[Jet; 4]> {
        let base = [&self.s, &self.t, &self.v, &self.lower];
        let make = |i: usize| {
            Jet([
                base[i].clone(),
                symmetric(a[i]),
                symmetric(b[i]),
                symmetric(ab[i]),
            ])
        };
        let s = make(0);
        let t = make(1);
        let v = make(2);
        let mut lower = make(3);
        for i in 1..4 {
            lower.0[i] =
                scale(&lower.0[i], 1. / (4. * SPEED_OF_LIGHT_AU.powi(2))).axpy(-1., &t.0[i])?;
        }
        Ok([s, t, v, lower])
    }

    fn mixed_lifts(&self, ctx: &Ctx, s: &Jet, t: &Jet, v: &Jet, lower: &Jet) -> Result<(Jet, Jet)> {
        let (sh, si) = jet::roots(ctx, &self.sh, &self.si, s)?;
        let (_, ti) = jet::roots(ctx, &self.th, &self.ti, t)?;
        let small = ti.scaled(2_f64.sqrt() * SPEED_OF_LIGHT_AU);
        let vv = si.transpose().mul(v)?.mul(&si)?;
        let tt = si.transpose().mul(t)?.mul(&small)?;
        let ww = small.transpose().mul(lower)?.mul(&small)?;
        let n = self.s.rows();
        let d: [Matrix<f64>; 4] = std::array::from_fn(|k| {
            let mut matrix = Matrix::square(2 * n);
            for i in 0..n {
                for j in 0..n {
                    matrix.set(i, j, vv.0[k].get(i, j));
                    matrix.set(i, j + n, tt.0[k].get(i, j));
                    matrix.set(j + n, i, tt.0[k].get(i, j));
                    matrix.set(i + n, j + n, ww.0[k].get(i, j));
                }
            }
            matrix
        });
        let derivatives = [
            self.projector_direction(ctx, &d[1])?,
            self.projector_direction(ctx, &d[2])?,
            self.mixed_projector(ctx, &d)?,
        ];
        let mut ll = Jet::constant(self.polar.matmul(&self.polar)?);
        let mut sl = Jet::constant(self.sl.clone());
        for (k, dp) in derivatives.iter().enumerate() {
            for i in 0..n {
                for j in 0..n {
                    ll.0[k + 1].set(i, j, dp.get(i, j));
                    sl.0[k + 1].set(i, j, dp.get(i + n, j));
                }
            }
        }
        let (polar, inverse) = jet::roots(ctx, &self.polar, &self.polar_inv, &ll)?;
        Ok((
            si.mul(&polar)?.mul(&sh)?,
            small.mul(&sl)?.mul(&inverse)?.mul(&sh)?,
        ))
    }

    fn mixed_projector(&self, ctx: &Ctx, d: &[Matrix<f64>; 4]) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        let n = self.s.rows();
        let a = congruence(&self.vectors, &d[1])?;
        let b = congruence(&self.vectors, &d[2])?;
        let ab = congruence(&self.vectors, &d[3])?;
        let first = |m: &Matrix<f64>| -> Result<Matrix<f64>> {
            let mut p = Matrix::square(2 * n);
            for i in 0..n {
                for j in n..2 * n {
                    let gap = self.energies[j] - self.energies[i];
                    if !gap.is_finite() || gap < SPEED_OF_LIGHT_AU.powi(2) {
                        return Err(numeric("unresolved mixed cross-branch denominator"));
                    }
                    let x = m.get(i, j) / gap;
                    p.set(i, j, x);
                    p.set(j, i, x);
                }
            }
            Ok(p)
        };
        let pa = first(&a)?;
        let pb = first(&b)?;
        // Differentiate P²=P: same-branch blocks are ±(Pa Pb+Pb Pa).
        let products = pa.matmul(&pb)?.axpy(1., &pb.matmul(&pa)?)?;
        // Differentiate [D,P]=0: [E,Pab]+[Da,Pb]+[Db,Pa]+[Dab,P]=0.
        let commutator = a
            .matmul(&pb)?
            .axpy(-1., &pb.matmul(&a)?)?
            .axpy(1., &b.matmul(&pa)?)?
            .axpy(-1., &pa.matmul(&b)?)?;
        let mut out = Matrix::square(2 * n);
        for i in 0..2 * n {
            for j in 0..2 * n {
                let value = if i < n && j < n {
                    products.get(i, j)
                } else if i >= n && j >= n {
                    -products.get(i, j)
                } else {
                    (commutator.get(i, j) + ab.get(i, j) * (f64::from(j >= n) - f64::from(i >= n)))
                        / (self.energies[j] - self.energies[i])
                };
                out.set(i, j, value);
            }
        }
        let out = self
            .vectors
            .matmul(&out)?
            .matmul(&self.vectors.transpose())?;
        if !out.all_finite() {
            return Err(numeric("nonfinite mixed electronic-projector response"));
        }
        ctx.check_cancelled()?;
        Ok(symmetric(&out))
    }
}

pub(super) fn combine(v: f64, a: f64, b: f64, ab: f64) -> HyperDual {
    HyperDual {
        value: Dual {
            value: v,
            derivative: a,
        },
        derivative: Dual {
            value: b,
            derivative: ab,
        },
    }
}

#[cfg(test)]
mod tests;
