//! Complete nuclear derivative of L^T r L + K^T p.r.p K/(4c²).
use super::{Molecular, MolecularDirection, invalid, md, numeric};
use crate::Axis;
use qemicore_common::{Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

const OUTPUT_BYTES: u64 = 1 << 20;
const ASSEMBLY_BYTES: u64 = 8 << 20;
/// Peak additional to the live molecular response reference and Hamiltonian.
/// One MiB output overlaps the complete native molecular first-response peak.
pub const POSITION_DIRECTION_BYTES: u64 = super::MOLECULAR_DIRECTION_BYTES + OUTPUT_BYTES;

/// Picture-changed position and overlap values with complete nuclear tangents.
#[derive(Debug)]
pub struct MolecularPosition<'ctx> {
    /// Cartesian position matrices in the contracted two-component AO basis.
    /// Values are Bohr; derivatives are per Bohr of the supplied nuclear seed.
    pub position: [Matrix<Dual>; 3],
    /// Matching overlap and derivative for electron-count conservation tests.
    pub overlap: Matrix<Dual>,
    /// Caller-supplied origin and its tangent, in Bohr and dimensionless units.
    pub origin: [Dual; 3],
    /// Raw differentiated lifted-metric defect; not a property-error bound.
    pub metric_residual: f64,
    _memory: Reservation<'ctx>,
}

impl Molecular<'_, '_, '_> {
    /// Differentiate all three electric positions including both component lifts.
    ///
    /// Origin tangents are explicit: zero for a fixed origin, or the physical
    /// nuclear-charge-centre tangent for a moving-origin dipole. No density,
    /// SCF, field response, finite difference or external implementation is used.
    /// Fixed contractions/radii and the prepared native s/p/d domain apply.
    ///
    /// # Errors
    /// Inherits the molecular directional guards, refuses nonfinite origins or
    /// origins outside 1e6 Bohr, insufficient admission and cancellation. The
    /// result retains one MiB independently of the reference until dropped.
    pub fn position<'out>(
        &self,
        ctx: &'out Ctx,
        direction: &[[f64; 3]],
        origin: [Dual; 3],
    ) -> Result<MolecularPosition<'out>> {
        let stage = ctx.stage("x2c/position-response");
        ctx.check_cancelled()?;
        if origin
            .iter()
            .any(|x| !x.value.is_finite() || x.value.abs() > 1e6 || !x.derivative.is_finite())
        {
            return Err(invalid(
                "position response requires a finite origin within 1e6 Bohr and finite origin tangent",
            ));
        }
        ctx.memory().check(POSITION_DIRECTION_BYTES)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let change = self.directional(ctx, direction)?;
        let position = {
            let _assembly = Reservation::new(ctx, ASSEMBLY_BYTES)?;
            self.position_matrices(ctx, direction, origin, &change)?
        };
        let result = MolecularPosition {
            position,
            overlap: change.overlap,
            origin,
            metric_residual: change.metric_residual,
            _memory: memory,
        };
        drop(stage);
        ctx.check_cancelled()?;
        Ok(result)
    }

    fn position_matrices(
        &self,
        ctx: &Ctx,
        direction: &[[f64; 3]],
        origin: [Dual; 3],
        change: &MolecularDirection<'_>,
    ) -> Result<[Matrix<Dual>; 3]> {
        let basis = self.h.expansion.basis();
        let n = basis.n_functions();
        let nc = self.h.overlap.rows();
        let large = lift(&self.h.large_component, &change.large_component);
        let small = lift(&self.h.small_component, &change.small_component);
        let positions: Vec<[Dual; 3]> = self
            .mol
            .atoms
            .iter()
            .zip(direction)
            .map(|(a, seed)| {
                let r = [a.position.x, a.position.y, a.position.z];
                std::array::from_fn(|k| Dual {
                    value: r[k],
                    derivative: seed[k],
                })
            })
            .collect();
        let offsets = basis.shell_offsets();
        let mut out = std::array::from_fn(|_| Matrix::<Dual>::zeros(nc, nc));
        for axis in Axis::ALL {
            let mut l = Matrix::<Dual>::zeros(n, n);
            let mut s = Matrix::<Dual>::zeros(n, n);
            for (i, si) in basis.shells.iter().enumerate() {
                for (j, sj) in basis.shells[..=i].iter().enumerate() {
                    ctx.check_cancelled()?;
                    let (ai, bj) = (positions[si.atom], positions[sj.atom]);
                    let dipole = md::dipole_at(si, sj, ai, bj, axis);
                    let overlap = md::overlap_kinetic_at(si, sj, ai, bj).0;
                    let momentum = md::momentum_position_at(ctx, si, sj, ai, bj, origin, axis)?;
                    for mu in 0..si.size() {
                        for nu in 0..sj.size() {
                            let (a, b, k) = (offsets[i] + mu, offsets[j] + nu, mu * sj.size() + nu);
                            let value = dipole[k] - origin[axis.index()] * overlap[k];
                            l.set(a, b, value);
                            l.set(b, a, value);
                            s.set(a, b, momentum[k]);
                            s.set(b, a, momentum[k]);
                        }
                    }
                }
            }
            let value = sandwich(&large, &l)?.axpy(
                Dual::constant(1. / (4. * SPEED_OF_LIGHT_AU.powi(2))),
                &sandwich(&small, &s)?,
            )?;
            if value
                .as_slice()
                .iter()
                .any(|x| !x.value.is_finite() || !x.derivative.is_finite())
            {
                return Err(numeric("nonfinite picture-changed position response"));
            }
            out[axis.index()] = value;
        }
        Ok(out)
    }
}

fn sandwich(c: &Matrix<Dual>, a: &Matrix<Dual>) -> Result<Matrix<Dual>> {
    let mut out = c.transpose().matmul(a)?.matmul(c)?;
    for j in 0..out.cols() {
        for i in 0..j {
            let value = Dual::constant(0.5) * out.get(i, j) + Dual::constant(0.5) * out.get(j, i);
            out.set(i, j, value);
            out.set(j, i, value);
        }
    }
    Ok(out)
}

fn lift(value: &Matrix<f64>, derivative: &Matrix<f64>) -> Matrix<Dual> {
    let mut out = Matrix::zeros(value.rows(), value.cols());
    for i in 0..value.rows() {
        for j in 0..value.cols() {
            out.set(
                i,
                j,
                Dual {
                    value: value.get(i, j),
                    derivative: derivative.get(i, j),
                },
            );
        }
    }
    out
}

#[cfg(test)]
mod tests;
