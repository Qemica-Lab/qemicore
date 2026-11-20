//! Wider-domain rule for the explicit analytic-angular wide driver.

use super::super::gauss_legendre_on;
use super::{
    Ctx, Grid, PreparedShell, RadialIntegral, Real, Reservation, Result, SampleScalar,
    SemilocalEcp, assemble, bounded_workspace_bytes, invalid, validate,
};

struct Plan {
    boundaries: [f64; 160],
    len: usize,
    panel_order: usize,
    count: usize,
}

impl Plan {
    fn new(spread: f64, panel_order: usize) -> Result<Self> {
        if !(1. ..=65536.).contains(&spread) || !(4..=24).contains(&panel_order) {
            return Err(invalid(
                "wide mesh requires spread 1..=65536 and panel order 4..=24",
            ));
        }
        let tightest = 1. / spread.sqrt();
        let mut width = 1.;
        while width > tightest {
            width *= 0.5;
        }
        if width < tightest {
            width *= 2.;
        }
        let mut plan = Self {
            boundaries: [0.; 160],
            len: 1,
            panel_order,
            count: 0,
        };
        // tightest <= width < 2*tightest. This fixed band covers every admitted
        // peak radius and sixteen further tightest widths, independently of
        // geometry. Wider Gaussian shoulders get the outer panels and tail.
        // One quantized width per panel also resolves the left neighborhood
        // of a quantization transition, where width approaches 2*tightest.
        for index in 1..=144 {
            plan.boundaries[plan.len] = f64::from(index) * width;
            plan.len += 1;
        }
        let mut edge = plan.boundaries[plan.len - 1];
        while edge < 1. {
            edge = (2. * edge).min(1.);
            plan.boundaries[plan.len] = edge;
            plan.len += 1;
        }
        plan.count = panel_order * (plan.len - 1 + 4);
        Ok(plan)
    }

    fn nodes(&self) -> (Vec<f64>, Vec<f64>) {
        let mut nodes = Vec::with_capacity(self.count);
        let mut weights = Vec::with_capacity(self.count);
        for ends in self.boundaries[..self.len].windows(2) {
            let (x, w) = gauss_legendre_on(self.panel_order, ends[0], ends[1]);
            nodes.extend(x.iter().map(|u| u / (1. + u)));
            weights.extend(x.iter().zip(w).map(|(u, w)| w / (1. + u).powi(2)));
        }
        let end = self.boundaries[self.len - 1];
        let (x, w) = gauss_legendre_on(4 * self.panel_order, end / (1. + end), 1.);
        nodes.extend(x);
        weights.extend(w);
        (nodes, weights)
    }
}

pub(in crate::relativistic::semilocal) fn integrate<'a, R: Real + SampleScalar>(
    ctx: &'a Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    panel_order: usize,
) -> Result<RadialIntegral<'a, R>> {
    let (nbf, scale, spread) = validate(ctx, shells, offsets, model, 65536., 128.)?;
    let plan = Plan::new(spread, panel_order)?;
    let terms = model.channels().iter().map(|c| c.corrections().len()).sum();
    let memory = Reservation::new(
        ctx,
        bounded_workspace_bytes::<R>(nbf, terms, plan.count, 4096)?,
    )?;
    let (nodes, weights) = plan.nodes();
    assemble(
        ctx,
        shells,
        offsets,
        model,
        nbf,
        Grid {
            scale,
            nodes,
            weights,
            memory,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::super::{ecp, prepare};
    use super::*;
    use qemicore_basis::{
        BasisSet, Shell,
        ecp::{GaussianTerm, LocalEcp, ProjectorChannel},
    };
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_tensor::{
        dual::{Dual, HyperDual},
        reduce::sum,
    };

    fn fixture() -> (BasisSet, SemilocalEcp) {
        fixture_at(65536.)
    }

    fn fixture_at(spread: f64) -> (BasisSet, SemilocalEcp) {
        let basis = BasisSet {
            name: "wide radial synthetic s fixture".into(),
            shells: vec![Shell::new(0, vec![16.], &[1.], Point::bohr(0., 0., 0.), 0).unwrap()],
        };
        let model = SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![]).unwrap(),
            vec![
                ProjectorChannel::new(0, vec![GaussianTerm::new(0, 16. / spread, 1.).unwrap()])
                    .unwrap(),
            ],
        )
        .unwrap();
        (basis, model)
    }

    fn close(got: f64, expected: f64, tolerance: f64) {
        assert!(
            (got - expected).abs() <= tolerance,
            "{got:e} != {expected:e}; tolerance {tolerance:e}"
        );
    }

    #[test]
    fn wide_mesh_has_positive_ordered_nodes_and_resolves_gaussian_moments() {
        for spread in [
            1., 2., 16., 4095.99, 4096., 4096.01, 16383.99, 16384., 65535.99, 65536.,
        ] {
            let plan = Plan::new(spread, 16).unwrap();
            let (x, w) = plan.nodes();
            assert_eq!(x.len(), plan.count);
            assert_eq!(w.len(), plan.count);
            assert!(plan.count <= 4096);
            assert!(x.windows(2).all(|p| p[0] < p[1]));
            assert!(x.iter().all(|&t| t > 0. && t < 1.));
            assert!(w.iter().all(|&weight| weight.is_finite() && weight > 0.));
            for exponent in [1., spread] {
                for power in [0, 2, 4] {
                    let values: Vec<_> = x
                        .iter()
                        .zip(&w)
                        .map(|(&t, &weight)| {
                            let u = t / (1. - t);
                            weight / (1. - t).powi(2) * u.powi(power) * (-exponent * u * u).exp()
                        })
                        .collect();
                    let factor = match power {
                        0 => 0.5,
                        2 => 0.25,
                        _ => 0.375,
                    };
                    let exact = factor * std::f64::consts::PI.sqrt()
                        / exponent.powf(f64::from(power + 1) / 2.);
                    close(sum(&values), exact, 2e-12 * exact);
                }
            }
        }
        for spread in [f64::NAN, 0., 65536.01] {
            assert!(Plan::new(spread, 16).is_err());
        }
        for order in [0, 3, 25, usize::MAX] {
            assert!(Plan::new(65536., order).is_err());
        }
    }

    #[test]
    fn wide_far_s_projector_matches_closed_nonzero_value_and_derivative() {
        for spread in [61631., 65535.99, 65536.] {
            check_far_s_projector(spread);
        }
    }

    fn check_far_s_projector(spread: f64) {
        let ctx = Ctx::new();
        let (basis, model) = fixture_at(spread);
        let shells = prepare(&basis);
        let a = 16.;
        let b = 16. / spread;
        let c: f64 = 2. * a + b;
        let q = 2. * a * b / c;
        let prefactor = std::f64::consts::PI.powf(1.5) * basis.shells[0].coefficients[0].powi(2)
            / (4. * a * a * c.sqrt());
        // F00(r)=sqrt(4*pi)*N*exp[-a(r²+d²)]*sinh(2*a*r*d)/(2*a*r*d).
        // Integrate r²*exp(-b*r²)*F00² on [0,infinity] by completing the square.
        // The stable closed result below is differentiated algebraically in d.
        for d in [4., 16., 31.75, 32.] {
            let e1 = (-q * d * d).exp();
            let e2 = (-2. * a * d * d).exp();
            let exact = prefactor * (e1 - e2) / (d * d);
            let derivative = prefactor
                * ((-2. * q * d * e1 + 4. * a * d * e2) / (d * d) - 2. * (e1 - e2) / (d * d * d));
            assert!(exact > 1e-6 && derivative.abs() > 1e-8);
            for axis in 0..3 {
                let mut offset = [Dual::constant(0.); 3];
                offset[axis] = Dual {
                    value: d,
                    derivative: 1.,
                };
                let fine = integrate(&ctx, &shells, &[offset], &model, 16).unwrap();
                let coarse = integrate(&ctx, &shells, &[offset], &model, 12).unwrap();
                close(fine.matrix[0].value, exact, 2e-11 * exact);
                close(
                    fine.matrix[0].derivative,
                    derivative,
                    2e-10 * derivative.abs(),
                );
                let values = fine.difference(&coarse, |x| x.value).unwrap();
                let derivatives = fine.difference(&coarse, |x| x.derivative).unwrap();
                assert!(values.net < 1e-12 && values.term_sum < 1e-12);
                assert!(derivatives.net < 1e-12 && derivatives.term_sum < 1e-12);
                // Seed-independent fixed nodes preserve values exactly.
                let scalar =
                    integrate(&ctx, &shells, &[offset.map(|x| x.value)], &model, 16).unwrap();
                assert_eq!(scalar.matrix[0].to_bits(), fine.matrix[0].value.to_bits());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn wide_domain_and_scalar_sized_live_reservations_are_enforced() {
        let (basis, model) = fixture();
        let shells = prepare(&basis);
        let count = Plan::new(65536., 16).unwrap().count;
        let quote = bounded_workspace_bytes::<f64>(1, 1, count, 4096).unwrap();
        assert!(bounded_workspace_bytes::<HyperDual>(1, 1, count, 4096).unwrap() > quote);
        let low = Ctx::new().with_memory_limit(quote - 1);
        assert!(integrate(&low, &shells, &[[32., 0., 0.]], &model, 16).is_err());
        assert_eq!(low.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(quote);
        let result = integrate(&ctx, &shells, &[[32., 0., 0.]], &model, 16).unwrap();
        assert_eq!(ctx.memory().used(), quote);
        assert!(integrate(&ctx, &shells, &[[32., 0., 0.]], &model, 12).is_err());
        drop(result);
        assert_eq!(ctx.memory().used(), 0);
        assert!(super::super::integrate(&ctx, &shells, &[[0.; 3]], &model, 256).is_err());
        assert!(
            integrate(
                &ctx,
                &shells,
                &[[f64::from_bits(32_f64.to_bits() + 1), 0., 0.]],
                &model,
                16
            )
            .is_err()
        );
        let mut invalid_basis = basis.clone();
        invalid_basis.shells[0].exponents[0] = f64::from_bits(16_f64.to_bits() + 1);
        assert!(integrate(&ctx, &prepare(&invalid_basis), &[[0.; 3]], &model, 16).is_err());
        let mut offsets = [[HyperDual::directions(0., 0., 0.); 3]];
        offsets[0][0].derivative.derivative = f64::NAN;
        assert!(integrate(&ctx, &shells, &offsets, &model, 16).is_err());
        ctx.cancel_token().cancel();
        assert!(integrate(&ctx, &shells, &[[0.; 3]], &model, 16).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn wide_cancellation_diagnostics_and_mixed_channels_are_worker_independent() {
        let ctx = Ctx::new();
        let (basis, _) = fixture();
        let shells = prepare(&basis);
        let model = SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![]).unwrap(),
            vec![
                ProjectorChannel::new(
                    0,
                    vec![
                        GaussianTerm::new(0, 16. / 65536., 1.).unwrap(),
                        GaussianTerm::new(0, 16. / 65536., -1.).unwrap(),
                    ],
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let offsets = [[
            HyperDual::directions(31.75, 1., 1.),
            HyperDual::constant(Dual::constant(0.)),
            HyperDual::constant(Dual::constant(0.)),
        ]];
        let mut previous = None;
        for threads in [1, 2, 8] {
            let fine = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| integrate(&ctx, &shells, &offsets, &model, 16).unwrap());
            let coarse = integrate(&ctx, &shells, &offsets, &model, 4).unwrap();
            let channels: [fn(HyperDual) -> f64; 4] = [
                |x| x.value.value,
                |x| x.value.derivative,
                |x| x.derivative.value,
                |x| x.derivative.derivative,
            ];
            for channel in channels {
                let changes = fine.difference(&coarse, channel).unwrap();
                assert_eq!(changes.net.to_bits(), 0_f64.to_bits());
                assert!(changes.term_sum > 1e-12);
                assert_eq!(changes.terms.len(), 2);
                close(changes.term_sum, sum(&changes.terms), 0.);
            }
            let bits: Vec<_> = fine
                .matrix
                .iter()
                .chain(fine.term_matrices.iter().flatten())
                .flat_map(|&v| channels.map(|channel| channel(v).to_bits()))
                .collect();
            if let Some(expected) = &previous {
                assert_eq!(&bits, expected);
            }
            previous = Some(bits);
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn wide_complete_spd_channel_blocks_match_exact_local_values_and_derivatives() {
        let ctx = Ctx::new();
        let mol = Molecule::new(
            vec![
                Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("He", Point::bohr(19.2, 0., 25.6)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
        let corrections: Vec<_> = [-2, -1, 0, 2]
            .into_iter()
            .map(|power| {
                GaussianTerm::new(power, 16. / 65536., 0.1 * f64::from(power + 3)).unwrap()
            })
            .collect();
        let local = LocalEcp::new(2, 0, corrections.clone()).unwrap();
        let model = SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![]).unwrap(),
            (0..=2)
                .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                .collect(),
        )
        .unwrap();
        for pure in [false, true] {
            let mut basis = BasisSet {
                name: "wide synthetic spd blocks".into(),
                shells: vec![],
            };
            for atom in 0..2 {
                for l in 0..=2 {
                    let mut shell = Shell::new(
                        l,
                        vec![16., 16. / 65536.],
                        &[0.7, 0.3],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap();
                    shell.pure = pure;
                    basis.shells.push(shell);
                }
            }
            let offsets: Vec<_> = basis
                .shells
                .iter()
                .map(|s| {
                    let d = [-s.center.x, -s.center.y, -s.center.z];
                    std::array::from_fn(|i| Dual {
                        value: d[i],
                        derivative: direction[0][i] - direction[s.atom][i],
                    })
                })
                .collect();
            let shells = prepare(&basis);
            let fine = integrate(&ctx, &shells, &offsets, &model, 16).unwrap();
            let coarse = integrate(&ctx, &shells, &offsets, &model, 12).unwrap();
            let exact = ecp::local_directional_terms(
                &ctx,
                &mol,
                &basis,
                &[ecp::Site {
                    atom: 0,
                    potential: &local,
                }],
                &direction,
            )
            .unwrap();
            let bare = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
            // One on-centre AO makes l<=2 completeness exact even with a
            // displaced partner; both off-centre AOs would require higher l.
            for mu in 0..if pure { 9 } else { 10 } {
                for nu in 0..basis.n_functions() {
                    let got = fine.matrix[mu * basis.n_functions() + nu];
                    close(
                        got.value,
                        exact.hamiltonian.attraction.get(mu, nu)
                            - bare.hamiltonian.attraction.get(mu, nu),
                        3e-10,
                    );
                    close(
                        got.derivative,
                        exact.attraction_derivative.get(mu, nu)
                            - bare.attraction_derivative.get(mu, nu),
                        3e-9,
                    );
                }
            }
            let values = fine.difference(&coarse, |x| x.value).unwrap();
            let derivatives = fine.difference(&coarse, |x| x.derivative).unwrap();
            assert!(values.net < 3e-10 && values.term_sum < 3e-10);
            assert!(derivatives.net < 3e-9 && derivatives.term_sum < 3e-9);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
