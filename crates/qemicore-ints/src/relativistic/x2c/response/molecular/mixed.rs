//! Native mixed nuclear integrals and recontracted decoupling response.
use super::super::mixed::{MIXED_BYTES, OUTPUT_BYTES, combine};
use super::{
    Ctx, Matrix, Molecular, NuclearModel, Reservation, Result, SampleScalar, assemble, congruence,
    invalid, numeric, point_repulsion,
};
use qemicore_tensor::dual::HyperDual;

/// Peak per mixed molecular direction, excluding the live references.
/// Includes 32 MiB integral assembly, the matrix response and 4 MiB output.
pub const MOLECULAR_MIXED_BYTES: u64 = MIXED_BYTES + (36 << 20);

/// Fixed-contraction/radius nuclear mixed response, not an SCF Hessian.
#[derive(Debug)]
pub struct MolecularMixed<'ctx> {
    /// Recontracted core with value, both first directions and mixed derivative.
    pub hcore: Matrix<HyperDual>,
    /// Recontracted overlap with all four channels.
    pub overlap: Matrix<HyperDual>,
    /// Physical nuclear pair energy with all four channels; no self energies.
    pub nuclear: HyperDual,
    /// Primitive-to-contracted large-component lift with all four channels.
    pub large_component: Matrix<HyperDual>,
    /// Primitive-to-contracted small-component lift with all four channels.
    pub small_component: Matrix<HyperDual>,
    /// Primitive lifted-metric defects: first, second and mixed channels.
    pub metric_residuals: [f64; 3],
    _memory: Reservation<'ctx>,
}

impl Molecular<'_, '_, '_> {
    /// Differentiate two nuclear directions and explicit mixed coordinate
    /// curvature, each one finite Cartesian triple per atom. An affine path
    /// has zero mixed coordinate curvature. Units follow the supplied seeds.
    ///
    /// Native nested-dual integrals and analytic projector/root response are
    /// used without displaced geometries. Primitive sharing, contractions,
    /// shell ordering and Gaussian RMS radii remain fixed.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite seeds or arithmetic, unresolved matrix
    /// response, cancellation or insufficient workspace. Retains 4 MiB.
    pub fn mixed<'out>(
        &self,
        ctx: &'out Ctx,
        first: &[[f64; 3]],
        second: &[[f64; 3]],
        mixed: &[[f64; 3]],
    ) -> Result<MolecularMixed<'out>> {
        ctx.check_cancelled()?;
        for seed in [first, second, mixed] {
            if seed.len() != self.mol.len() || seed.iter().flatten().any(|x| !x.is_finite()) {
                return Err(invalid(
                    "molecular mixed X2C response requires three finite atom-ordered seeds",
                ));
            }
        }
        ctx.memory().check(MOLECULAR_MIXED_BYTES)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let _assembly = Reservation::new(ctx, 32 << 20)?;
        let stage = ctx.stage("x2c/molecular-mixed");
        ctx.check_cancelled()?;
        let positions: Vec<[HyperDual; 3]> = self
            .mol
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let p = [a.position.x, a.position.y, a.position.z];
                std::array::from_fn(|k| combine(p[k], first[i][k], second[i][k], mixed[i][k]))
            })
            .collect();
        let matrices = assemble(
            ctx,
            self.mol,
            self.h.expansion.basis(),
            &self.h.nuclear_model,
            &positions,
        )?;
        let channels: [[_; 4]; 3] =
            std::array::from_fn(|k| matrices.each_ref().map(|m| channel(m, k + 1)));
        let got = self.reference.mixed(
            ctx,
            channels[0].each_ref(),
            channels[1].each_ref(),
            channels[2].each_ref(),
        )?;
        let c = self.h.expansion.transformation();
        let nuclear = match &self.h.nuclear_model {
            NuclearModel::Point => point_repulsion(self.mol, &positions),
            NuclearModel::Gaussian(g) => g.repulsion_at(ctx, self.mol, &positions)?,
        };
        if !nuclear.is_finite() {
            return Err(numeric("nonfinite mixed nuclear pair response"));
        }
        let result = MolecularMixed {
            hcore: contract(&got.hcore, c, &self.h.hcore, true)?,
            overlap: contract(&got.overlap, c, &self.h.overlap, true)?,
            large_component: contract(&got.large_component, c, &self.h.large_component, false)?,
            small_component: contract(&got.small_component, c, &self.h.small_component, false)?,
            nuclear,
            metric_residuals: got.metric_residuals,
            _memory: memory,
        };
        drop(got);
        drop(stage);
        ctx.check_cancelled()?;
        Ok(result)
    }
}

fn channel(m: &Matrix<HyperDual>, k: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            let v = m.get(i, j);
            out.set(
                i,
                j,
                [
                    v.value.value,
                    v.value.derivative,
                    v.derivative.value,
                    v.derivative.derivative,
                ][k],
            );
        }
    }
    out
}

fn contract(
    m: &Matrix<HyperDual>,
    c: &Matrix<f64>,
    value: &Matrix<f64>,
    both: bool,
) -> Result<Matrix<HyperDual>> {
    let transform = |k| {
        let d = channel(m, k);
        if both { congruence(c, &d) } else { d.matmul(c) }
    };
    let ds = [transform(1)?, transform(2)?, transform(3)?];
    if ds.iter().any(|d| !d.all_finite()) {
        return Err(numeric("nonfinite recontracted mixed X2C response"));
    }
    let mut out = Matrix::zeros(value.rows(), value.cols());
    for i in 0..out.rows() {
        for j in 0..out.cols() {
            out.set(
                i,
                j,
                combine(
                    value.get(i, j),
                    ds[0].get(i, j),
                    ds[1].get(i, j),
                    ds[2].get(i, j),
                ),
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
