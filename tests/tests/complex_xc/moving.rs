use super::super::directional::{MovingWaves, tangents};
use super::*;
use qemicore_scf::cpks::complex::{Reference, Settings, directional as moving};
use sampled::directional::Direction;

fn functional(name: usize) -> Box<dyn Functional> {
    match name {
        0 => Box::new(Polynomial(true)),
        1 => Box::new(Svwn),
        2 => Box::new(Pbe),
        _ => Box::new(Pbe0),
    }
}
fn add(a: &Matrix<C>, b: &Matrix<C>, s: f64) -> Matrix<C> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&a, &b)| a + b.scale(s))
            .collect(),
    )
    .unwrap()
}
fn scale(a: &Matrix<C>, s: f64) -> Matrix<C> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|z| z.scale(s)).collect(),
    )
    .unwrap()
}
struct Path {
    rates: [C; 2],
    weight_rate: f64,
    metric: Matrix<C>,
    core: Matrix<C>,
    explicit: Matrix<C>,
    points: Vec<[Length; 3]>,
    weights: Vec<f64>,
}
impl Path {
    fn new() -> Self {
        let (points, weights) = grid(64);
        Self {
            rates: [C::new(0.13, 0.07), C::new(-0.09, -0.04)],
            weight_rate: 0.06,
            metric: scale(&Matrix::identity(2), TAU),
            core: matrix(-TAU, 0.5 * TAU, C::new(0.2, 0.3)),
            explicit: matrix(0.1, -0.2, C::new(-0.07, 0.04)),
            points,
            weights,
        }
    }
    fn basis(&self, t: f64) -> MovingWaves {
        MovingWaves {
            t,
            rates: self.rates,
            phases: [C::ONE; 2],
        }
    }
    fn operators(&self, ctx: &Ctx, t: f64) -> (Matrix<C>, Matrix<C>) {
        let mut b = Matrix::square(2);
        for i in 0..2 {
            b.set(i, i, C::ONE + self.rates[i].scale(t));
        }
        let measure = 1. + self.weight_rate * t;
        (
            scale(
                &hermitian::congruence(ctx, &self.metric, &b).unwrap(),
                measure,
            ),
            scale(
                &hermitian::congruence(ctx, &add(&self.core, &self.explicit, t), &b).unwrap(),
                measure,
            ),
        )
    }
    fn derivatives(&self) -> (Matrix<C>, Matrix<C>) {
        let mut ds = Matrix::square(2);
        let mut dh = Matrix::square(2);
        for j in 0..2 {
            for i in 0..=j {
                let rate = self.rates[i].conj() + self.rates[j] + C::real(self.weight_rate);
                let a = self.metric.get(i, j) * rate;
                let b = self.core.get(i, j) * rate + self.explicit.get(i, j);
                let (a, b) = if i == j {
                    (C::real(a.re), C::real(b.re))
                } else {
                    (a, b)
                };
                ds.set(i, j, a);
                ds.set(j, i, a.conj());
                dh.set(i, j, b);
                dh.set(j, i, b.conj());
            }
        }
        (ds, dh)
    }
    fn integrator(&self, ctx: &Ctx, name: usize, t: f64) -> ComplexIntegrator {
        let weights: Vec<_> = self
            .weights
            .iter()
            .map(|w| w * (1. + self.weight_rate * t))
            .collect();
        ComplexIntegrator::new(
            ctx,
            functional(name),
            &self.basis(t),
            &self.points,
            &weights,
            0,
        )
        .unwrap()
    }
}

#[test]
fn moving_complex_samples_feed_relaxed_metric_response_and_pulay_energy() {
    let ctx = Ctx::new();
    let path = Path::new();
    let interaction = Zero(2);
    let (ds, dh) = path.derivatives();
    let (values, gradients) = tangents(&path.points, path.rates, [C::ONE; 2]);
    let dw: Vec<_> = path.weights.iter().map(|w| w * path.weight_rate).collect();
    for name in 0..4 {
        for closed in [true, false] {
            let xc = path.integrator(&ctx, name, 0.);
            let state = solve(&ctx, &path.metric, &path.core, &interaction, &xc, closed);
            let explicit = xc
                .directional_response(
                    &ctx,
                    state.channels.each_ref().map(|s| &s.density),
                    Direction {
                        values: &values,
                        gradients: Some(&gradients),
                        weights: &dw,
                    },
                )
                .unwrap();
            let df = [
                add(&dh, explicit.potential.alpha(), 1.),
                add(&dh, explicit.potential.beta(), 1.),
            ];
            let reference = Reference {
                overlap: &path.metric,
                fock: state.channels.each_ref().map(|s| &s.fock),
                coefficients: state.channels.each_ref().map(|s| &s.coefficients),
                occupied: state.channels.each_ref().map(|s| s.occupied),
                restricted: closed,
            };
            let result = moving::run(
                &ctx,
                reference,
                moving::Perturbation {
                    overlap: &ds,
                    fock_explicit: df.each_ref(),
                },
                &interaction,
                Some(&xc),
                Settings::default(),
            )
            .unwrap();
            let energy_derivative =
                state
                    .channels
                    .iter()
                    .fold(explicit.energy_derivative, |sum, s| {
                        let w = hermitian::congruence(&ctx, &s.fock, &s.density).unwrap();
                        sum + trace(&s.density, &dh) - trace(&w, &ds)
                    });
            for step in [1e-4, 5e-5] {
                let displaced = |t| {
                    let (s, h) = path.operators(&ctx, t);
                    let xc = path.integrator(&ctx, name, t);
                    solve(&ctx, &s, &h, &interaction, &xc, closed)
                };
                let plus = displaced(step);
                let minus = displaced(-step);
                assert!(
                    ((plus.energy_total - minus.energy_total) / (2. * step) - energy_derivative)
                        .abs()
                        < 2e-8
                );
                for spin in 0..2 {
                    for (a, p, m) in [
                        (
                            &result.channels()[spin].density,
                            &plus.channels[spin].density,
                            &minus.channels[spin].density,
                        ),
                        (
                            &result.channels()[spin].fock,
                            &plus.channels[spin].fock,
                            &minus.channels[spin].fock,
                        ),
                    ] {
                        for ((&a, &p), &m) in
                            a.as_slice().iter().zip(p.as_slice()).zip(m.as_slice())
                        {
                            assert!(((p - m).scale(0.5 / step) - a).abs() < 2e-7);
                        }
                    }
                }
            }
        }
    }
}
