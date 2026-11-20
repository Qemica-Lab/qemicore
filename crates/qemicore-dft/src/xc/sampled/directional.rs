//! Explicit fixed-density XC derivatives from supplied quadrature tangents.
//!
//! The caller supplies derivatives of sampled basis values, Cartesian spatial
//! gradients and complete quadrature weights with respect to one parameter.
//! Values include any point/basis motion; gradient tangents include any changes
//! of Cartesian components. Topology/order and the functional are fixed. This
//! boundary cannot infer or certify geometry derivatives from a value-only basis.

use super::{Integrator, bounded, invalid, overflow, table_bytes};
use crate::{
    functional::DENSITY_CUTOFF,
    xc::{POINT_CHUNK, XcPotential, axpy3, response::linearized_samples, sampled_numeric},
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, complex::Complex, dense::Matrix};
use rayon::prelude::*;
use std::ops::{Add, AddAssign, Mul};

/// Borrowed derivatives in the integrator's exact point/function ordering.
#[derive(Debug, Clone, Copy)]
pub struct Direction<'a, S: SampleScalar = f64> {
    /// `d phi_mu(r_p)/dt`, indexed `p * functions + mu`.
    pub values: &'a [S],
    /// `d grad(phi_mu(r_p))/dt`, indexed `(p * functions + mu) * 3 + axis`.
    /// Required for GGA; optional for LDA. Includes point and frame motion.
    pub gradients: Option<&'a [S]>,
    /// Complete weight/measure/Jacobian derivative for every ordered point.
    pub weights: &'a [f64],
}

/// Explicit energy and potential derivatives at fixed one-spin AO densities.
#[derive(Debug)]
pub struct Response<S: SampleScalar = f64> {
    /// Full weight/energy product rule, not half a density/potential trace.
    pub energy_derivative: f64,
    /// Fixed-AO-density explicit potential derivative, in the original basis.
    /// Add density response separately; exact exchange is not included.
    pub potential: XcPotential<S>,
    _storage: Ctx,
}

trait Value: SampleScalar + Add<Output = Self> + AddAssign + Mul<Output = Self> {
    fn conjugate(self) -> Self;
    fn real(self) -> f64;
    fn scale(self, value: f64) -> Self;
    fn from_real(value: f64) -> Self;
}
impl Value for f64 {
    fn conjugate(self) -> Self {
        self
    }
    fn real(self) -> f64 {
        self
    }
    fn scale(self, value: f64) -> Self {
        self * value
    }
    fn from_real(value: f64) -> Self {
        value
    }
}
impl Value for Complex {
    fn conjugate(self) -> Self {
        self.conj()
    }
    fn real(self) -> f64 {
        self.re
    }
    fn scale(self, value: f64) -> Self {
        self.scale(value)
    }
    fn from_real(value: f64) -> Self {
        Self::real(value)
    }
}

#[derive(Clone, Copy, Default)]
struct Term {
    energy: f64,
    scale: [f64; 2],
    change: [f64; 2],
    vector: [[f64; 3]; 2],
    delta_vector: [[f64; 3]; 2],
    active: bool,
}
fn output_bytes<S: SampleScalar>(n: usize, closed: bool) -> Result<u64> {
    bounded(
        table_bytes::<S>(n, n, false)?
            .checked_mul(if closed { 1 } else { 2 })
            .and_then(|v| v.checked_add(8)),
    )
}
fn scratch_bytes<S: SampleScalar>(n: usize, points: usize) -> Result<u64> {
    let rows = table_bytes::<S>(n, points.div_ceil(POINT_CHUNK), false)?;
    bounded(
        (points as u64)
            .checked_mul(size_of::<Term>() as u64)
            .and_then(|v| rows.checked_mul(2).and_then(|r| v.checked_add(r))),
    )
}

fn validate<S: Value>(
    xc: &Integrator<S>,
    ctx: &Ctx,
    reference: [&Matrix<S>; 2],
    d: Direction<'_, S>,
) -> Result<()> {
    ctx.check_cancelled()?;
    xc.storage.check_cancelled()?;
    let values = xc.values.values.len();
    let gradients = values.checked_mul(3).ok_or_else(overflow)?;
    if d.values.len() != values
        || d.weights.len() != xc.points()
        || d.gradients.is_some_and(|g| g.len() != gradients)
        || (xc.gradients && d.gradients.is_none())
    {
        return Err(invalid(
            "direction tables must match the ordered samples and include GGA gradients",
        ));
    }
    for chunk in d
        .values
        .chunks(8192)
        .chain(d.gradients.unwrap_or(&[]).chunks(8192))
    {
        ctx.check_cancelled()?;
        xc.storage.check_cancelled()?;
        if chunk.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite basis direction"));
        }
    }
    for chunk in d.weights.chunks(8192) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite weight direction"));
        }
    }
    let n = xc.functions();
    for p in reference {
        if p.rows() != n || p.cols() != n {
            return Err(invalid("density shape must match the basis"));
        }
        for j in 0..n {
            ctx.check_cancelled()?;
            xc.storage.check_cancelled()?;
            for i in 0..n {
                if !p.get(i, j).is_finite() || p.get(i, j) != p.get(j, i).conjugate() {
                    return Err(invalid(
                        "directional reference must be finite and exactly Hermitian",
                    ));
                }
            }
        }
    }
    Ok(())
}

// P=C C-dagger: rho=sum phi_mu P_mu,nu conj(phi_nu). Exact Hermiticity
// supplies conjugate product-rule partners; both complex channels stay present.
fn sample<S: Value>(
    xc: &Integrator<S>,
    ctx: &Ctx,
    p: usize,
    density: &Matrix<S>,
    d: Direction<'_, S>,
    scratch: &mut [Vec<S>; 2],
) -> Result<(f64, f64, [f64; 3], [f64; 3])> {
    let n = xc.functions();
    let phi = xc.values.row(p);
    let dp = &d.values[p * n..(p + 1) * n];
    let [row, delta_row] = scratch;
    row.fill(S::ZERO);
    delta_row.fill(S::ZERO);
    for nu in 0..n {
        if nu.is_multiple_of(64) {
            ctx.check_cancelled()?;
            xc.storage.check_cancelled()?;
        }
        for (mu, (value, delta)) in row.iter_mut().zip(delta_row.iter_mut()).enumerate() {
            *value += density.get(mu, nu) * phi[nu].conjugate();
            *delta += density.get(mu, nu) * dp[nu].conjugate();
        }
    }
    let mut rho = S::ZERO;
    let mut drho = S::ZERO;
    let mut g = [S::ZERO; 3];
    let mut dg = [S::ZERO; 3];
    for mu in 0..n {
        rho += phi[mu] * row[mu];
        drho += dp[mu] * row[mu];
        if xc.gradients {
            let grad = xc.values.gradient(p, mu);
            let delta = d.gradients.expect("validated GGA gradient table");
            for axis in 0..3 {
                g[axis] += grad[axis] * row[mu];
                dg[axis] += delta[(p * n + mu) * 3 + axis] * row[mu] + grad[axis] * delta_row[mu];
            }
        }
    }
    if [rho, drho]
        .into_iter()
        .chain(g)
        .chain(dg)
        .any(|x| !x.is_finite())
    {
        return Err(sampled_numeric("nonfinite sampled geometry density"));
    }
    Ok((
        rho.real(),
        2. * drho.real(),
        g.map(|v| 2. * v.real()),
        dg.map(|v| 2. * v.real()),
    ))
}

fn point<S: Value>(
    xc: &Integrator<S>,
    ctx: &Ctx,
    p: usize,
    reference: [&Matrix<S>; 2],
    d: Direction<'_, S>,
    closed: bool,
    scratch: &mut [Vec<S>; 2],
) -> Result<Term> {
    let w = xc.weights[p];
    let dw = d.weights[p];
    if w == 0. && dw == 0. {
        return Ok(Term::default());
    }
    let a = sample(xc, ctx, p, reference[0], d, scratch)?;
    let b = if closed {
        a
    } else {
        sample(xc, ctx, p, reference[1], d, scratch)?
    };
    if [a.0, b.0].into_iter().any(|r| !r.is_finite() || r < 0.) {
        return Err(invalid(
            "directional reference spin density must be finite and nonnegative",
        ));
    }
    if a.0 + b.0 < DENSITY_CUTOFF {
        return Ok(Term::default());
    }
    let linear = linearized_samples(
        xc.functional.as_ref(),
        ([a.0, b.0], [a.2, b.2]),
        ([a.1, b.1], [a.3, b.3]),
        Some((closed, xc.gradients)),
    )?;
    let v = linear.potential;
    let dv = linear.change;
    let vector = [
        axpy3(2. * v.v_sigma_aa, a.2, v.v_sigma_ab, b.2),
        axpy3(2. * v.v_sigma_bb, b.2, v.v_sigma_ab, a.2),
    ];
    let delta = [
        axpy3(2. * dv.v_sigma_aa, a.2, dv.v_sigma_ab, b.2),
        axpy3(2. * dv.v_sigma_bb, b.2, dv.v_sigma_ab, a.2),
    ];
    let change = [
        axpy3(2. * v.v_sigma_aa, a.3, v.v_sigma_ab, b.3),
        axpy3(2. * v.v_sigma_bb, b.3, v.v_sigma_ab, a.3),
    ];
    let t = Term {
        energy: dw * v.e + w * dv.e,
        scale: [w * v.v_rho_alpha, w * v.v_rho_beta],
        change: [
            dw * v.v_rho_alpha + w * dv.v_rho_alpha,
            dw * v.v_rho_beta + w * dv.v_rho_beta,
        ],
        vector: vector.map(|v| v.map(|x| w * x)),
        delta_vector: std::array::from_fn(|s| {
            std::array::from_fn(|a| dw * vector[s][a] + w * (delta[s][a] + change[s][a]))
        }),
        active: true,
    };
    if [t.energy]
        .into_iter()
        .chain(t.scale)
        .chain(t.change)
        .chain(t.vector.into_iter().flatten())
        .chain(t.delta_vector.into_iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err(sampled_numeric("nonfinite sampled geometry term"));
    }
    Ok(t)
}

fn assemble<S: Value>(
    xc: &Integrator<S>,
    ctx: &Ctx,
    d: Direction<'_, S>,
    terms: &[Term],
    spin: usize,
) -> Result<Matrix<S>> {
    let n = xc.functions();
    let mut data = vec![S::ZERO; n * n];
    data.par_chunks_mut(n)
        .enumerate()
        .try_for_each(|(nu, column)| -> Result<()> {
            for (p, t) in terms.iter().enumerate() {
                if p.is_multiple_of(POINT_CHUNK) {
                    ctx.check_cancelled()?;
                    xc.storage.check_cancelled()?;
                }
                if !t.active {
                    continue;
                }
                let phi = xc.values.row(p);
                let dp = &d.values[p * n..(p + 1) * n];
                for mu in 0..=nu {
                    let mut value = (phi[mu].conjugate() * phi[nu]).scale(t.change[spin])
                        + (dp[mu].conjugate() * phi[nu] + phi[mu].conjugate() * dp[nu])
                            .scale(t.scale[spin]);
                    if xc.gradients {
                        let g = xc.values.gradients_at(p).expect("owned GGA gradients");
                        let dg = d.gradients.expect("validated GGA direction");
                        for axis in 0..3 {
                            let i = 3 * mu + axis;
                            let j = 3 * nu + axis;
                            let product = g[i].conjugate() * phi[nu] + phi[mu].conjugate() * g[j];
                            let delta = dg[p * n * 3 + i].conjugate() * phi[nu]
                                + g[i].conjugate() * dp[nu]
                                + dp[mu].conjugate() * g[j]
                                + phi[mu].conjugate() * dg[p * n * 3 + j];
                            value += product.scale(t.delta_vector[spin][axis])
                                + delta.scale(t.vector[spin][axis]);
                        }
                    }
                    column[mu] += value;
                }
            }
            if column.iter().any(|x| !x.is_finite()) {
                return Err(sampled_numeric("nonfinite sampled geometry potential"));
            }
            column[nu] = S::from_real(column[nu].real());
            Ok(())
        })?;
    for nu in 0..n {
        ctx.check_cancelled()?;
        xc.storage.check_cancelled()?;
        for mu in 0..nu {
            data[mu * n + nu] = data[nu * n + mu].conjugate();
        }
    }
    Matrix::from_col_major(n, n, data)
}

fn run<S: Value>(
    xc: &Integrator<S>,
    ctx: &Ctx,
    reference: [&Matrix<S>; 2],
    d: Direction<'_, S>,
    closed: bool,
) -> Result<Response<S>> {
    validate(xc, ctx, reference, d)?;
    let output = output_bytes::<S>(xc.functions(), closed)?;
    let scratch = scratch_bytes::<S>(xc.functions(), xc.points())?;
    ctx.memory().check(
        output
            .checked_add(scratch)
            .filter(|&v| isize::try_from(v).is_ok())
            .ok_or_else(overflow)?,
    )?;
    let storage = ctx
        .child("xc/sampled/directional/output")
        .reserve_memory(output)?;
    let work = ctx
        .child("xc/sampled/directional/work")
        .reserve_memory(scratch)?;
    let mut terms = vec![Term::default(); xc.points()];
    terms
        .par_chunks_mut(POINT_CHUNK)
        .enumerate()
        .try_for_each(|(chunk, terms)| -> Result<()> {
            let mut scratch = [vec![S::ZERO; xc.functions()], vec![S::ZERO; xc.functions()]];
            for (offset, t) in terms.iter_mut().enumerate() {
                work.check_cancelled()?;
                xc.storage.check_cancelled()?;
                *t = point(
                    xc,
                    &work,
                    chunk * POINT_CHUNK + offset,
                    reference,
                    d,
                    closed,
                    &mut scratch,
                )?;
            }
            Ok(())
        })?;
    let energy_derivative = terms.iter().map(|t| t.energy).sum::<f64>();
    let alpha = assemble(xc, &work, d, &terms, 0)?;
    let potential = if closed {
        XcPotential::Same(alpha)
    } else {
        XcPotential::PerSpin {
            alpha,
            beta: assemble(xc, &work, d, &terms, 1)?,
        }
    };
    ctx.check_cancelled()?;
    xc.storage.check_cancelled()?;
    if !energy_derivative.is_finite() {
        return Err(sampled_numeric("nonfinite sampled geometry energy"));
    }
    Ok(Response {
        energy_derivative,
        potential,
        _storage: storage,
    })
}

macro_rules! directional_api {
    ($scalar:ty) => {
        impl Integrator<$scalar> {
            /// Retained directional output bytes, excluding caller-owned inputs.
            /// # Errors
            /// Refuses checked size/address-space overflow.
            pub fn directional_output_bytes(&self, closed: bool) -> Result<u64> {
                output_bytes::<$scalar>(self.functions(), closed)
            }
            /// Combined output and transient directional workspace. Only output
            /// remains charged after success; reference/direction tables are extra.
            /// # Errors
            /// Refuses checked size/address-space overflow.
            pub fn directional_workspace_bytes(&self, closed: bool) -> Result<u64> {
                self.directional_output_bytes(closed)?
                    .checked_add(scratch_bytes::<$scalar>(self.functions(), self.points())?)
                    .filter(|&v| isize::try_from(v).is_ok())
                    .ok_or_else(overflow)
            }
            /// Explicit fixed-density energy/potential derivative from supplied
            /// basis/point/weight tangents. Inputs are exactly symmetric/Hermitian
            /// one-spin densities; active reference spin densities are nonnegative.
            /// Preserves signed/zero weights, ordered sums and piecewise cutoffs.
            /// No exact exchange, density relaxation, geometry sampling or change
            /// of functional parameters is inferred. Returned storage is retained.
            /// # Errors
            /// Refuses malformed/nonfinite tables or densities, invalid/unsupported
            /// functional actions, byte overflow, memory exhaustion and owner/caller
            /// cancellation. No partial response is returned.
            pub fn directional_response(
                &self,
                ctx: &Ctx,
                reference: [&Matrix<$scalar>; 2],
                direction: Direction<'_, $scalar>,
            ) -> Result<Response<$scalar>> {
                run(self, ctx, reference, direction, false)
            }
            /// Closed-spin explicit derivative from one spin's half-density.
            /// Both reference/derivative spin coefficients must agree exactly.
            /// # Errors
            /// As [`Self::directional_response`].
            pub fn directional_response_closed(
                &self,
                ctx: &Ctx,
                half: &Matrix<$scalar>,
                direction: Direction<'_, $scalar>,
            ) -> Result<Response<$scalar>> {
                run(self, ctx, [half, half], direction, true)
            }
        }
    };
}
directional_api!(f64);
directional_api!(Complex);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_sized_quotes_cover_large_regions_and_refuse_overflow() {
        let real = output_bytes::<f64>(300, false).unwrap();
        let complex = output_bytes::<Complex>(300, false).unwrap();
        assert_eq!(real, 300 * 300 * 16 + 8);
        assert_eq!(complex, 2 * (real - 8) + 8);
        let real = scratch_bytes::<f64>(2, 8193).unwrap();
        let complex = scratch_bytes::<Complex>(2, 8193).unwrap();
        assert!(real > 1 << 20);
        assert_eq!(
            complex - real,
            2 * 2 * 8193_u64.div_ceil(POINT_CHUNK as u64) * 8
        );
        for n in [0, usize::MAX] {
            assert!(output_bytes::<f64>(n, false).is_err());
            assert!(output_bytes::<Complex>(n, true).is_err());
        }
        assert!(scratch_bytes::<Complex>(2, usize::MAX).is_err());
    }
}
