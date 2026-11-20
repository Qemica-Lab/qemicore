//! Streamed AO/density product rules and the actual functional's second kernel.

use super::{Dual, HyperDual, Integrator, Matrix, Result, Scalar, invalid, numeric};
use crate::{
    basis_eval::HESSIAN_INDEX,
    functional::{DENSITY_CUTOFF, Density, Value},
};
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dual::Real;

pub(super) struct Scratch {
    samples: Vec<[HyperDual; 4]>,
    row: Vec<HyperDual>,
    column: Vec<HyperDual>,
}

impl Scratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            samples: vec![[HyperDual::ZERO; 4]; n],
            row: vec![HyperDual::ZERO; n],
            column: vec![HyperDual::ZERO; n],
        }
    }

    fn density(
        &mut self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        gga: bool,
    ) -> Result<(HyperDual, [HyperDual; 3])> {
        self.row.fill(HyperDual::ZERO);
        self.column.fill(HyperDual::ZERO);
        for (nu, phi_nu) in self.samples.iter().enumerate() {
            if nu.is_multiple_of(64) {
                ctx.check_cancelled()?;
            }
            for (mu, &element) in density.column(nu).iter().enumerate() {
                let element = HyperDual::directions(element, 0., 0.);
                self.row[mu] += element * phi_nu[0];
                self.column[nu] += element * self.samples[mu][0];
            }
        }
        let mut rho = HyperDual::ZERO;
        let mut gradient = [HyperDual::ZERO; 3];
        for (mu, phi) in self.samples.iter().enumerate() {
            // Do not skip a zero primal AO: its nuclear tangents may be nonzero.
            rho += phi[0] * self.row[mu];
            if gga {
                let weight = self.row[mu] + self.column[mu];
                for (a, g) in gradient.iter_mut().enumerate() {
                    *g += weight * phi[a + 1];
                }
            }
        }
        Ok((rho, gradient))
    }
}

pub(super) fn finite(x: HyperDual) -> bool {
    [
        x.value.value,
        x.value.derivative,
        x.derivative.value,
        x.derivative.derivative,
    ]
    .iter()
    .all(|x| x.is_finite())
}

fn seeded(value: f64, first: f64, second: f64, mixed: f64) -> HyperDual {
    HyperDual {
        value: Dual {
            value,
            derivative: first,
        },
        derivative: Dual {
            value: second,
            derivative: mixed,
        },
    }
}

fn dot(a: [HyperDual; 3], b: [HyperDual; 3]) -> HyperDual {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

fn density(x: [f64; 5]) -> Density {
    Density {
        rho_alpha: x[0],
        rho_beta: x[1],
        sigma_aa: x[2],
        sigma_ab: x[3],
        sigma_bb: x[4],
    }
}

fn contract(v: Value, x: [f64; 5]) -> f64 {
    v.v_rho_alpha * x[0]
        + v.v_rho_beta * x[1]
        + v.v_sigma_aa * x[2]
        + v.v_sigma_ab * x[3]
        + v.v_sigma_bb * x[4]
}

impl Integrator<'_> {
    pub(super) fn sample(&self, p: usize, u: &[[f64; 3]], v: &[[f64; 3]], scratch: &mut Scratch) {
        let xc = &self.first.xc;
        let values = &self.first.values;
        let owner = xc.grid.owners[p];
        let hessians = if xc.gradients {
            &self.first.hessians
        } else {
            &self.lda_hessians
        };
        for (mu, sample) in scratch.samples.iter_mut().enumerate() {
            let atom = self.first.atoms[mu];
            let du: [f64; 3] = std::array::from_fn(|a| u[owner][a] - u[atom][a]);
            let dv: [f64; 3] = std::array::from_fn(|a| v[owner][a] - v[atom][a]);
            let gradient = values.gradient(p, mu);
            let h = |a: usize, b: usize| hessians[(p * values.nbf + mu) * 6 + HESSIAN_INDEX[a][b]];
            let mut first = 0.;
            let mut second = 0.;
            let mut mixed = 0.;
            for a in 0..3 {
                first += gradient[a] * du[a];
                second += gradient[a] * dv[a];
                for (b, &v) in dv.iter().enumerate() {
                    mixed += h(a, b) * du[a] * v;
                }
            }
            sample[0] = seeded(values.row(p)[mu], first, second, mixed);
            if let Some(third) = &self.third {
                for a in 0..3 {
                    let mut first = 0.;
                    let mut second = 0.;
                    let mut mixed = 0.;
                    for b in 0..3 {
                        first += h(a, b) * du[b];
                        second += h(a, b) * dv[b];
                        for (c, &v) in dv.iter().enumerate() {
                            mixed += third.get(p, mu, [a, b, c]) * du[b] * v;
                        }
                    }
                    sample[a + 1] = seeded(gradient[a], first, second, mixed);
                }
            }
        }
    }

    pub(super) fn point_energy(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        scratch: &mut Scratch,
    ) -> Result<HyperDual> {
        if scratch.samples.iter().flatten().any(|&x| !finite(x)) {
            return Err(numeric());
        }
        let (ra, ga) = scratch.density(ctx, reference[0], self.first.xc.gradients)?;
        let (rb, gb) = scratch.density(ctx, reference[1], self.first.xc.gradients)?;
        let inputs = [ra, rb, dot(ga, ga), dot(ga, gb), dot(gb, gb)];
        if inputs.iter().any(|&x| !finite(x)) {
            return Err(numeric());
        }
        if ra.value.value < 0. || rb.value.value < 0. {
            return Err(invalid("sampled spin densities must be nonnegative"));
        }
        if ra.value.value + rb.value.value < DENSITY_CUTOFF {
            return Ok(HyperDual::ZERO);
        }
        let value = inputs.map(|x| x.value.value);
        let first = inputs.map(|x| x.value.derivative);
        let second = inputs.map(|x| x.derivative.value);
        let mixed = inputs.map(|x| x.derivative.derivative);
        let linear = self
            .first
            .xc
            .functional
            .linearize(&density(value), &density(second))?;
        let result = seeded(
            linear.potential.e,
            contract(linear.potential, first),
            linear.change.e,
            contract(linear.potential, mixed) + contract(linear.change, first),
        );
        if !finite(result) {
            return Err(numeric());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_primal_ao_and_zero_density_gradient_keep_second_order_terms() {
        let ctx = Ctx::new();
        let mut scratch = Scratch::new(1);
        scratch.samples[0] = [
            seeded(0., 1., 2., 3.),
            seeded(3., 4., 5., 6.),
            HyperDual::ZERO,
            HyperDual::ZERO,
        ];
        let density = Matrix::from_col_major(1, 1, vec![1.]).unwrap();
        let (rho, gradient) = scratch.density(&ctx, &density, true).unwrap();
        let channels = |x: HyperDual| {
            [
                x.value.value,
                x.value.derivative,
                x.derivative.value,
                x.derivative.derivative,
            ]
        };
        // Independent polynomial identities: rho=phi^2, grad(rho)=2 phi grad(phi).
        assert_eq!(
            channels(rho).map(f64::to_bits),
            [0., 0., 0., 4.].map(f64::to_bits)
        );
        assert_eq!(
            channels(gradient[0]).map(f64::to_bits),
            [0., 6., 12., 44.].map(f64::to_bits)
        );
        assert_eq!(
            channels(dot(gradient, gradient)).map(f64::to_bits),
            [0., 0., 0., 144.].map(f64::to_bits)
        );
    }
}
