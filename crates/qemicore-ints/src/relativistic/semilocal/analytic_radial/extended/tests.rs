use super::super::super::prepare;
use super::*;
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel},
};
use qemicore_mol::Point;
use qemicore_tensor::{dual::Dual, reduce::sum};

fn fixture(spread: f64) -> (BasisSet, SemilocalEcp) {
    (
        BasisSet {
            name: "extended native radial test".into(),
            shells: vec![Shell::new(0, vec![16.], &[1.], Point::bohr(0., 0., 0.), 0).unwrap()],
        },
        SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![]).unwrap(),
            vec![
                ProjectorChannel::new(0, vec![GaussianTerm::new(0, 16. / spread, 1.).unwrap()])
                    .unwrap(),
            ],
        )
        .unwrap(),
    )
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:e} != {b:e}, allowance {tolerance:e}"
    );
}

#[test]
fn extended_panels_resolve_moments_and_boundary_peaks() {
    let ctx = Ctx::new();
    for spread in [
        1.,
        65535.99,
        65536.,
        262_143.99,
        262_144.,
        1_048_575.99,
        1_048_576.,
    ] {
        for distance in [1, 128, 512, 4096] {
            let envelope = Envelope {
                exponent_ratio: 1 << 20,
                scaled_displacement: distance,
            };
            let plan = Plan::new(spread, 16, envelope).unwrap();
            let (nodes, weights) = plan.nodes(&ctx).unwrap();
            assert_eq!(nodes.len(), plan.count);
            assert!(plan.count <= MAX_NODES);
            assert!(nodes.windows(2).all(|p| p[0] < p[1]));
            assert!(weights.iter().all(|v| v.is_finite() && *v > 0.));
            for exponent in [1., spread] {
                for (power, factor) in [(0, 0.5), (2, 0.25), (4, 0.375)] {
                    let values: Vec<_> = nodes
                        .iter()
                        .zip(&weights)
                        .map(|(&t, &w)| {
                            let u = t / (1. - t);
                            w / (1. - t).powi(2) * u.powi(power) * (-exponent * u * u).exp()
                        })
                        .collect();
                    let exact = factor * std::f64::consts::PI.sqrt()
                        / exponent.powf(f64::from(power + 1) / 2.);
                    close(sum(&values), exact, 2e-12 * exact);
                }
            }
            if distance >= 128 {
                // A narrow Gaussian centered at the last admitted peak; its
                // omitted negative-radius tail is below exp(-128^2).
                let centre = f64::from(distance) / spread.sqrt();
                let values: Vec<_> = nodes
                    .iter()
                    .zip(&weights)
                    .map(|(&t, &w)| {
                        let delta = t / (1. - t) - centre;
                        w / (1. - t).powi(2) * (-spread * delta * delta).exp()
                    })
                    .collect();
                let exact = (std::f64::consts::PI / spread).sqrt();
                close(sum(&values), exact, 2e-9 * exact);
            }
        }
    }
}

#[test]
fn distant_nonzero_projectors_match_closed_values_and_derivatives() {
    let ctx = Ctx::new();
    for (spread, distance) in [
        (65536., 256),
        (262_143.99, 512),
        (1_048_576., 512),
        (1_048_576., 4096),
    ] {
        let (basis, model) = fixture(spread);
        let shells = prepare(&basis);
        let envelope = Envelope {
            exponent_ratio: 1 << 20,
            scaled_displacement: distance,
        };
        let a = 16.;
        let b = a / spread;
        let c: f64 = 2. * a + b;
        let q = 2. * a * b / c;
        let d = f64::from(distance) / a.sqrt();
        let factor = std::f64::consts::PI.powf(1.5) * basis.shells[0].coefficients[0].powi(2)
            / (4. * a * a * c.sqrt());
        let e1 = (-q * d * d).exp();
        let e2 = (-2. * a * d * d).exp();
        let exact = factor * (e1 - e2) / (d * d);
        let derivative = factor
            * ((-2. * q * d * e1 + 4. * a * d * e2) / (d * d) - 2. * (e1 - e2) / (d * d * d));
        assert!(exact > 0. && derivative.abs() > 0.);
        for axis in 0..3 {
            let mut offset = [Dual::constant(0.); 3];
            offset[axis] = Dual {
                value: d,
                derivative: 1.,
            };
            let fine = integrate(&ctx, &shells, &[offset], &model, 16, envelope).unwrap();
            let coarse = integrate(&ctx, &shells, &[offset], &model, 12, envelope).unwrap();
            close(fine.matrix[0].value, exact, 2e-11 * exact);
            close(
                fine.matrix[0].derivative,
                derivative,
                2e-10 * derivative.abs(),
            );
            assert!(fine.difference(&coarse, |v| v.value).unwrap().term_sum < 1e-12);
            assert!(fine.difference(&coarse, |v| v.derivative).unwrap().term_sum < 1e-12);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn old_wide_envelope_has_identical_nodes_results_and_all_term_bits() {
    let ctx = Ctx::new();
    for spread in [1., 4095.99, 65536.] {
        let (basis, model) = fixture(spread);
        let shells = prepare(&basis);
        for order in [12, 16, 20, 24] {
            let offset = [[
                Dual {
                    value: 3.,
                    derivative: 0.25,
                },
                Dual::constant(1.),
                Dual::constant(2.),
            ]];
            let old = super::super::wide::integrate(&ctx, &shells, &offset, &model, order).unwrap();
            let new = integrate(
                &ctx,
                &shells,
                &offset,
                &model,
                order,
                Envelope {
                    exponent_ratio: 65536,
                    scaled_displacement: 128,
                },
            )
            .unwrap();
            assert_eq!(old.order, new.order);
            for (a, b) in old
                .matrix
                .iter()
                .chain(old.term_matrices.iter().flatten())
                .zip(new.matrix.iter().chain(new.term_matrices.iter().flatten()))
            {
                assert_eq!(a.value.to_bits(), b.value.to_bits());
                assert_eq!(a.derivative.to_bits(), b.derivative.to_bits());
            }
        }
    }
}

#[test]
fn raw_term_cancellation_preserves_mixed_derivative_evidence_and_worker_bits() {
    use qemicore_tensor::dual::HyperDual;
    let ctx = Ctx::new();
    let (basis, _) = fixture(1_048_576.);
    let shells = prepare(&basis);
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(0, 16. / 1_048_576., 1.).unwrap(),
                    GaussianTerm::new(0, 16. / 1_048_576., -1.).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let envelope = Envelope::default();
    let offset = [[
        HyperDual::directions(127.75, 1., 1.),
        HyperDual::directions(0., 0., 0.),
        HyperDual::directions(0., 0., 0.),
    ]];
    let channels: [fn(HyperDual) -> f64; 4] = [
        |v| v.value.value,
        |v| v.value.derivative,
        |v| v.derivative.value,
        |v| v.derivative.derivative,
    ];
    let mut previous = None;
    for workers in [1, 2, 8] {
        let fine = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| integrate(&ctx, &shells, &offset, &model, 16, envelope).unwrap());
        let coarse = integrate(&ctx, &shells, &offset, &model, 4, envelope).unwrap();
        for channel in channels {
            let delta = fine.difference(&coarse, channel).unwrap();
            assert_eq!(delta.net.to_bits(), 0_f64.to_bits());
            assert!(delta.term_sum > 0.);
            assert_eq!(delta.terms.len(), 2);
            close(delta.term_sum, sum(&delta.terms), 0.);
        }
        let bits: Vec<_> = fine
            .matrix
            .iter()
            .chain(fine.term_matrices.iter().flatten())
            .flat_map(|&v| channels.map(|f| f(v).to_bits()))
            .collect();
        if let Some(expected) = &previous {
            assert_eq!(&bits, expected);
        }
        previous = Some(bits);
        assert!(
            ctx.memory().used()
                > bounded_workspace_bytes::<f64>(1, 2, fine.order, MAX_NODES).unwrap()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn envelope_admission_lifetime_limits_and_grid_cancellation() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{Arc, Mutex};
    struct Stop(Mutex<Option<Ctx>>);
    impl ProgressSink for Stop {
        fn emit(&self, p: &Progress) {
            if p.stage.contains("ecp_extended_radial_grid") {
                self.0
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .cancel_token()
                    .cancel();
            }
        }
    }
    let (basis, model) = fixture(1_048_576.);
    let shells = prepare(&basis);
    let envelope = Envelope::default();
    let offsets = [[0., 0., 128.]];
    let plan = Plan::new(1_048_576., 16, envelope).unwrap();
    let bytes = bounded_workspace_bytes::<f64>(1, 1, plan.count, MAX_NODES).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = integrate(&ctx, &shells, &offsets, &model, 16, envelope).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(
        integrate(&ctx, &shells, &offsets, &model, 16, envelope)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        integrate(&short, &shells, &offsets, &model, 16, envelope)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let stop = Arc::new(Stop(Mutex::new(None)));
    let cancelled = Ctx::new().with_progress(stop.clone());
    *stop.0.lock().unwrap() = Some(cancelled.clone());
    assert_eq!(
        integrate(&cancelled, &shells, &offsets, &model, 16, envelope)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
    stop.0.lock().unwrap().take();
    for envelope in [
        Envelope {
            exponent_ratio: 0,
            scaled_displacement: 1,
        },
        Envelope {
            exponent_ratio: (1 << 20) + 1,
            scaled_displacement: 1,
        },
        Envelope {
            exponent_ratio: 1,
            scaled_displacement: 0,
        },
        Envelope {
            exponent_ratio: 1,
            scaled_displacement: 4097,
        },
    ] {
        assert!(Plan::new(1., 16, envelope).is_err());
    }
    assert!(integrate(&ctx, &shells, &[[0., 0., 128.01]], &model, 16, envelope).is_err());
    assert!(Plan::new(f64::NAN, 16, envelope).is_err());
}
