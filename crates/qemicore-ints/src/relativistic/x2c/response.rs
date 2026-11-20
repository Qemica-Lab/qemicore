//! Analytic first and mixed response of the native scalar one-electron X2C map.
//!
//! Differentiate the electronic spectral projector, not individual eigenvectors:
//! only electronic/positronic gaps occur. Degeneracy inside either branch is
//! harmless. Differentiate each positive metric root by its Sylvester equation.
//! The resulting large/small lift derivatives include decoupling response; they
//! are not the fixed-decoupling property convention in [`super::picture_change`].
//! No displaced matrix evaluation or external engine is used.
//! Mixed response differentiates projector idempotence/commutation and positive
//! roots a second time; molecular mixed directions retain explicit coordinate
//! curvature with native nested-dual integrals. This is not SCF relaxation.

use super::{
    Hamiltonian, RESIDUAL_TOL, congruence, decouple, dirac, eigen_residual, electronic_blocks,
    invalid, numeric, roots, scale, symmetric,
};
use qemicore_common::{Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_tensor::{dense::Matrix, linalg::eigh, workspace::Reservation};

mod mixed;
mod molecular;
pub use mixed::{MIXED_BYTES, MixedDirection};
pub use molecular::{
    MOLECULAR_DIRECTION_BYTES, MOLECULAR_MIXED_BYTES, MOLECULAR_PREPARE_BYTES, Molecular,
    MolecularDirection, MolecularMixed, MolecularPosition, POSITION_DIRECTION_BYTES,
};

/// Conservative peak preparation bytes for the complete 128-AO domain.
pub const PREPARE_BYTES: u64 = 41 << 20;
/// Peak per-direction bytes, in addition to the live reference (9 MiB).
pub const DIRECTION_BYTES: u64 = 33 << 20;
const REFERENCE_BYTES: u64 = 8 << 20;
const SCRATCH_BYTES: u64 = 32 << 20;
const OUTPUT_BYTES: u64 = 1 << 20;

/// Prepared electronic projector and metrics for repeated independent directions.
/// The 9 MiB retained allowance includes the unchanged native Hamiltonian.
#[derive(Debug)]
pub struct Reference<'ctx> {
    h: Hamiltonian<'ctx>,
    s: Matrix<f64>,
    t: Matrix<f64>,
    v: Matrix<f64>,
    lower: Matrix<f64>,
    sh: Matrix<f64>,
    si: Matrix<f64>,
    th: Matrix<f64>,
    ti: Matrix<f64>,
    vectors: Matrix<f64>,
    energies: Vec<f64>,
    polar: Matrix<f64>,
    polar_inv: Matrix<f64>,
    sl: Matrix<f64>,
    _memory: Reservation<'ctx>,
}

/// Directional derivatives in the original supplied AO basis.
#[derive(Debug)]
pub struct Direction<'ctx> {
    /// Derivative of the two-component one-electron Hamiltonian.
    pub hcore: Matrix<f64>,
    /// Derivative of the original overlap.
    pub overlap: Matrix<f64>,
    /// Derivative of the large-component lift R.
    pub large_component: Matrix<f64>,
    /// Derivative of the small RKB coefficient lift XR.
    pub small_component: Matrix<f64>,
    /// Scaled residual of the differentiated lifted-metric identity.
    pub metric_residual: f64,
    _memory: Reservation<'ctx>,
}

impl<'ctx> Reference<'ctx> {
    /// Prepare the same Hamiltonian as [`super::decouple`] and its response data.
    ///
    /// # Errors
    /// Inherits all native matrix/metric/branch limits, cancellation and memory
    /// guards. Input matrices are copied; no caller mutation can stale this state.
    pub fn new(
        ctx: &'ctx Ctx,
        s: &Matrix<f64>,
        t: &Matrix<f64>,
        v: &Matrix<f64>,
        w: &Matrix<f64>,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        ctx.memory().check(PREPARE_BYTES)?;
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let h = decouple(ctx, s, t, v, w)?;
        let _scratch = Reservation::new(ctx, SCRATCH_BYTES)?;
        let (sh, si) = roots(ctx, s)?;
        let (th, ti) = roots(ctx, t)?;
        let lower = scale(w, 1. / (4. * SPEED_OF_LIGHT_AU.powi(2))).axpy(-1., t)?;
        let d = dirac(
            &si,
            &scale(&ti, 2_f64.sqrt() * SPEED_OF_LIGHT_AU),
            t,
            v,
            &lower,
        )?;
        let magnitude = d.max_abs().max(1.);
        let scaled = scale(&d, 1. / magnitude);
        let (values, vectors) = eigh(ctx, &scaled)?;
        if eigen_residual(&scaled, &values, &vectors)? > RESIDUAL_TOL {
            return Err(numeric("unresolved response reference spectrum"));
        }
        let (a, b) = electronic_blocks(&vectors, s.rows());
        let (polar, polar_inv) = roots(ctx, &a.matmul(&a.transpose())?)?;
        let sl = b.matmul(&a.transpose())?;
        ctx.check_cancelled()?;
        Ok(Self {
            h,
            s: s.clone(),
            t: t.clone(),
            v: v.clone(),
            lower,
            sh,
            si,
            th,
            ti,
            vectors,
            energies: values.into_iter().map(|x| x * magnitude).collect(),
            polar,
            polar_inv,
            sl,
            _memory: memory,
        })
    }

    /// The unmodified native value calculation; no finite differences are used.
    pub fn hamiltonian(&self) -> &Hamiltonian<'ctx> {
        &self.h
    }

    /// Apply one symmetric finite perturbation `(S', T', V', W')`.
    ///
    /// Derivatives are with respect to the caller's parameter. The same scalar
    /// potential must underlie V and W; this cannot be inferred from matrices.
    /// This is Hamiltonian response, not orbital/SCF relaxation or a Hessian.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite/asymmetric tangents, arithmetic overflow,
    /// failed differentiated metric residual, cancellation or memory exhaustion.
    /// Retains 1 MiB until drop; the reference's live storage is additional.
    pub fn directional<'a>(
        &self,
        ctx: &'a Ctx,
        ds: &Matrix<f64>,
        dt: &Matrix<f64>,
        dv: &Matrix<f64>,
        dw: &Matrix<f64>,
    ) -> Result<Direction<'a>> {
        ctx.check_cancelled()?;
        let n = self.s.rows();
        for m in [ds, dt, dv, dw] {
            if m.rows() != n
                || m.cols() != n
                || !m.all_finite()
                || !m.is_symmetric(1e-12 * m.max_abs())
            {
                return Err(invalid(
                    "X2C response requires matching finite symmetric tangents",
                ));
            }
        }
        ctx.memory().check(DIRECTION_BYTES)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let _scratch = Reservation::new(ctx, SCRATCH_BYTES)?;
        let (r, xr) = self.lifts(ctx, ds, dt, dv, dw)?;
        let v = Jet::new(self.v.clone(), symmetric(dv));
        let t = Jet::new(self.t.clone(), symmetric(dt));
        let lower = Jet::new(
            self.lower.clone(),
            scale(dw, 1. / (4. * SPEED_OF_LIGHT_AU.powi(2))).axpy(-1., dt)?,
        );
        let cross = r.transpose().mul(&t)?.mul(&xr)?;
        let h = r
            .transpose()
            .mul(&v)?
            .mul(&r)?
            .add(&cross)?
            .add(&cross.transpose())?
            .add(&xr.transpose().mul(&lower)?.mul(&xr)?)?;
        let s = Jet::new(self.s.clone(), symmetric(ds));
        let metric = r.transpose().mul(&s)?.mul(&r)?.add(
            &xr.transpose()
                .mul(&t)?
                .mul(&xr)?
                .scaled(1. / (2. * SPEED_OF_LIGHT_AU.powi(2))),
        )?;
        let error = congruence(&self.si, &metric.d.axpy(-1., ds)?)?;
        let derivative_scale = congruence(&self.si, ds)?.max_abs().max(1.);
        let metric_residual = error.max_abs() / derivative_scale;
        if !error.all_finite() || !metric_residual.is_finite() || metric_residual > 1e-7 {
            return Err(numeric("differentiated X2C metric residual exceeds 1e-7"));
        }
        if [&h.d, &r.d, &xr.d].iter().any(|m| !m.all_finite()) {
            return Err(numeric("nonfinite X2C response"));
        }
        ctx.check_cancelled()?;
        Ok(Direction {
            hcore: symmetric(&h.d),
            overlap: ds.clone(),
            large_component: r.d,
            small_component: xr.d,
            metric_residual,
            _memory: memory,
        })
    }

    fn lifts(
        &self,
        ctx: &Ctx,
        ds: &Matrix<f64>,
        dt: &Matrix<f64>,
        dv: &Matrix<f64>,
        dw: &Matrix<f64>,
    ) -> Result<(Jet, Jet)> {
        let (sh, si) = root_pair(ctx, &self.sh, &self.si, ds)?;
        let (_, ti) = root_pair(ctx, &self.th, &self.ti, dt)?;
        let small = ti.scaled(2_f64.sqrt() * SPEED_OF_LIGHT_AU);
        let t = Jet::new(self.t.clone(), symmetric(dt));
        let v = Jet::new(self.v.clone(), symmetric(dv));
        let lower = Jet::new(
            self.lower.clone(),
            scale(dw, 1. / (4. * SPEED_OF_LIGHT_AU.powi(2))).axpy(-1., dt)?,
        );
        let vv = si.transpose().mul(&v)?.mul(&si)?;
        let tt = si.transpose().mul(&t)?.mul(&small)?;
        let ww = small.transpose().mul(&lower)?.mul(&small)?;
        let n = self.s.rows();
        let mut dd = Matrix::square(2 * n);
        for i in 0..n {
            for j in 0..n {
                dd.set(i, j, vv.d.get(i, j));
                dd.set(i, j + n, tt.d.get(i, j));
                dd.set(j + n, i, tt.d.get(i, j));
                dd.set(i + n, j + n, ww.d.get(i, j));
            }
        }
        let dp = self.projector_direction(ctx, &dd)?;
        let mut dll = Matrix::square(n);
        let mut dsl = Matrix::square(n);
        for i in 0..n {
            for j in 0..n {
                dll.set(i, j, dp.get(i, j));
                dsl.set(i, j, dp.get(i + n, j));
            }
        }
        let (polar, inv) = root_pair(ctx, &self.polar, &self.polar_inv, &dll)?;
        let r = si.mul(&polar)?.mul(&sh)?;
        let xr = small
            .mul(&Jet::new(self.sl.clone(), dsl))?
            .mul(&inv)?
            .mul(&sh)?;
        Ok((r, xr))
    }

    fn projector_direction(&self, ctx: &Ctx, dd: &Matrix<f64>) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        let n = self.s.rows();
        let transformed = congruence(&self.vectors, dd)?;
        let mut response = Matrix::square(2 * n);
        for a in 0..n {
            for i in n..2 * n {
                let gap = self.energies[i] - self.energies[a];
                if !gap.is_finite() || gap < SPEED_OF_LIGHT_AU.powi(2) {
                    return Err(numeric("unresolved cross-branch response denominator"));
                }
                let x = transformed.get(a, i) / gap;
                response.set(a, i, x);
                response.set(i, a, x);
            }
        }
        let dp = self
            .vectors
            .matmul(&response)?
            .matmul(&self.vectors.transpose())?;
        if !dp.all_finite() {
            return Err(numeric("nonfinite electronic-projector response"));
        }
        ctx.check_cancelled()?;
        Ok(symmetric(&dp))
    }
}

// If B²=A, B B'+B' B=A'. Positive root eigenvalue sums never divide
// differences inside a degenerate metric eigenspace.
fn root_pair(
    ctx: &Ctx,
    root: &Matrix<f64>,
    inverse: &Matrix<f64>,
    da: &Matrix<f64>,
) -> Result<(Jet, Jet)> {
    ctx.check_cancelled()?;
    let magnitude = root.max_abs();
    let (values, vectors) = eigh(ctx, &scale(root, 1. / magnitude))?;
    let mut tangent = congruence(&vectors, da)?;
    for i in 0..root.rows() {
        for j in 0..root.cols() {
            let denominator = (values[i] + values[j]) * magnitude;
            if !denominator.is_finite() || denominator <= 0. {
                return Err(numeric("unresolved positive-root response"));
            }
            tangent.set(i, j, tangent.get(i, j) / denominator);
        }
    }
    let dr = symmetric(&vectors.matmul(&tangent)?.matmul(&vectors.transpose())?);
    let di = scale(&inverse.matmul(&dr)?.matmul(inverse)?, -1.);
    if !dr.all_finite() || !di.all_finite() {
        return Err(numeric("nonfinite positive-root response"));
    }
    Ok((
        Jet::new(root.clone(), dr),
        Jet::new(inverse.clone(), symmetric(&di)),
    ))
}

// First-order matrix product rules, using the existing fixed-order native
// reductions independently in both channels. No eigensolver is differentiated.
struct Jet {
    v: Matrix<f64>,
    d: Matrix<f64>,
}
impl Jet {
    fn new(v: Matrix<f64>, d: Matrix<f64>) -> Self {
        Self { v, d }
    }
    fn mul(&self, b: &Self) -> Result<Self> {
        Ok(Self::new(
            self.v.matmul(&b.v)?,
            self.d.matmul(&b.v)?.axpy(1., &self.v.matmul(&b.d)?)?,
        ))
    }
    fn add(&self, b: &Self) -> Result<Self> {
        Ok(Self::new(self.v.axpy(1., &b.v)?, self.d.axpy(1., &b.d)?))
    }
    fn transpose(&self) -> Self {
        Self::new(self.v.transpose(), self.d.transpose())
    }
    fn scaled(&self, x: f64) -> Self {
        Self::new(scale(&self.v, x), scale(&self.d, x))
    }
}

#[cfg(test)]
mod tests;
