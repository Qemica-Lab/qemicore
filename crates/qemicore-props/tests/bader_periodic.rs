//! Periodic face topology, checked without a periodic chemistry engine.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_props::bader::{self, Grid, Partition};
use qemicore_tensor::dual::Dual;

fn grid(counts: [usize; 3], spacing: [f64; 3]) -> Grid {
    Grid::periodic([Length::bohr(0.); 3], spacing.map(Length::bohr), counts).unwrap()
}

fn integrate(ctx: &Ctx, p: &Partition<'_, '_>, field: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; p.basins().len()];
    p.integrate_into(ctx, field, &mut out).unwrap();
    out
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 5e-12 * (1. + b.abs()), "{a} vs {b}");
}

#[test]
fn seam_plateaus_merge_without_finite_boundary_flags_or_lost_fractional_flux() {
    let ctx = Ctx::new();
    let g = grid([5, 2, 2], [1.; 3]);
    let rho: Vec<_> = [3., 1., 2., 1., 3.]
        .into_iter()
        .flat_map(|r| [r; 4])
        .collect();
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    assert_eq!(p.method(), bader::PERIODIC_METHOD);
    assert_eq!(p.basins().len(), 2);
    assert_eq!(p.basins()[0].representative, 0);
    assert_eq!(p.basins()[0].maximum_points, 8);
    assert_eq!(p.basins()[1].representative, 8);
    assert_eq!(p.basins()[1].maximum_points, 4);
    assert!(p.basins().iter().all(|b| !b.boundary_maximum));
    assert_eq!(p.maximum_basin(19), Some(0));
    assert_eq!(p.maximum_basin(4), None);
    assert_eq!(p.maximum_basin(20), None);
    assert_eq!(p.plateau_points(), 20);
    for (got, expected) in integrate(&ctx, &p, &rho)
        .into_iter()
        .zip([88. / 3., 32. / 3.])
    {
        close(got, expected);
    }
    let mut field = vec![0.; 20];
    field[4] = 1.;
    let weights = integrate(&ctx, &p, &field);
    close(weights[0], 2. / 3.);
    close(weights[1], 1. / 3.);
    let closed = Grid::new([Length::bohr(0.); 3], [Length::bohr(1.); 3], [5, 2, 2]).unwrap();
    let finite = Partition::new(&ctx, &closed, &rho).unwrap();
    assert_eq!(finite.method(), bader::METHOD);
    assert_eq!(finite.basins().len(), 3);
    assert!(finite.basins().iter().all(|b| b.boundary_maximum));
    drop((finite, p));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn two_sample_axes_keep_two_distinct_faces_in_the_flux_ratio() {
    let ctx = Ctx::new();
    let g = grid([2, 3, 2], [1.; 3]);
    let mut rho = vec![0.; g.len()];
    rho[0] = 1.;
    rho[6] = 3.;
    rho[2] = 2.;
    rho[4] = 2.;
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    assert_eq!(p.basins().len(), 2);
    assert_eq!(p.basins()[0].representative, 2);
    assert_eq!(p.basins()[1].representative, 6);
    let mut probe = vec![0.; g.len()];
    probe[0] = 1.;
    let actual = integrate(&ctx, &p, &probe);
    // Two x faces each have delta 2; two y faces each have delta 1.
    // Deduplicating the x neighbor would incorrectly give one half to each.
    close(actual[0], 1. / 3.);
    close(actual[1], 2. / 3.);
}

// Independent modulo enumeration. Do not deduplicate two different faces
// that happen to reach the same point when one axis contains two samples.
fn uphill(i: usize, counts: [usize; 3], h: [f64; 3], rho: &[f64]) -> Vec<(usize, f64)> {
    let c = [
        i / (counts[1] * counts[2]),
        i / counts[2] % counts[1],
        i % counts[2],
    ];
    let mut edges = Vec::new();
    for axis in 0..3 {
        for sign in [-1_isize, 1] {
            let mut next = c;
            let coordinate = isize::try_from(c[axis]).unwrap() + sign;
            next[axis] =
                usize::try_from(coordinate.rem_euclid(isize::try_from(counts[axis]).unwrap()))
                    .unwrap();
            let j = (next[0] * counts[1] + next[1]) * counts[2] + next[2];
            if rho[j] > rho[i] {
                edges.push((j, (rho[j] - rho[i]) / h[axis].powi(2)));
            }
        }
    }
    edges
}

fn forward_weights(counts: [usize; 3], h: [f64; 3], rho: &[f64]) -> (Vec<usize>, Vec<Vec<f64>>) {
    let maxima: Vec<_> = (0..rho.len())
        .filter(|&i| uphill(i, counts, h, rho).is_empty())
        .collect();
    let mut weights = vec![vec![0.; maxima.len()]; rho.len()];
    let mut order: Vec<_> = (0..rho.len()).collect();
    order.sort_by(|&a, &b| rho[b].total_cmp(&rho[a]));
    for i in order {
        let edges = uphill(i, counts, h, rho);
        if edges.is_empty() {
            weights[i][maxima.binary_search(&i).unwrap()] = 1.;
        } else {
            let sum: f64 = edges.iter().map(|(_, w)| w).sum();
            for (j, flux) in edges {
                let source = weights[j].clone();
                for (weight, v) in weights[i].iter_mut().zip(source) {
                    *weight += flux / sum * v;
                }
            }
        }
    }
    (maxima, weights)
}

#[test]
fn every_periodic_point_weight_matches_independent_dense_forward_recurrence() {
    for counts in [[2, 3, 4], [3, 4, 5]] {
        let ctx = Ctx::new();
        let h = [0.5, 1., 2.];
        let g = grid(counts, h);
        let rho: Vec<_> = (0..g.len())
            .map(|i| ((17 * i) % g.len() + 1) as f64)
            .collect();
        let (maxima, weights) = forward_weights(counts, h, &rho);
        assert!(maxima.len() > 1);
        let p = Partition::new(&ctx, &g, &rho).unwrap();
        assert_eq!(
            p.basins()
                .iter()
                .map(|b| b.representative)
                .collect::<Vec<_>>(),
            maxima
        );
        assert_eq!(p.plateau_points(), 0);
        let mut split = false;
        for (i, expected) in weights.iter().enumerate() {
            let mut probe = vec![0.; g.len()];
            probe[i] = 1.;
            let actual = integrate(&ctx, &p, &probe);
            for (&a, &b) in actual.iter().zip(expected) {
                close(a, g.cell_volume() * b);
            }
            close(actual.iter().sum(), g.cell_volume());
            split |= actual.iter().filter(|&&v| v > 0.).count() > 1;
        }
        assert!(split);
    }
}

#[test]
fn signed_and_dual_fields_conserve_both_channels_at_fixed_periodic_weights() {
    let ctx = Ctx::new();
    let g = grid([3, 4, 5], [0.5, 1., 2.]);
    let rho: Vec<_> = (0..g.len())
        .map(|i| ((17 * i) % g.len() + 1) as f64)
        .collect();
    let (_, weights) = forward_weights(g.counts(), [0.5, 1., 2.], &rho);
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    let field: Vec<_> = (0..g.len())
        .map(|i| Dual {
            value: (i as f64 - 30.) / 7.,
            derivative: (i as f64 * 0.7).cos(),
        })
        .collect();
    let mut out = vec![Dual::constant(0.); p.basins().len()];
    p.integrate_into(&ctx, &field, &mut out).unwrap();
    for (b, actual) in out.iter().enumerate() {
        close(
            actual.value,
            field
                .iter()
                .enumerate()
                .map(|(i, v)| v.value * weights[i][b])
                .sum(),
        );
        close(
            actual.derivative,
            field
                .iter()
                .enumerate()
                .map(|(i, v)| v.derivative * weights[i][b])
                .sum(),
        );
    }
    close(
        out.iter().map(|v| v.value).sum(),
        field.iter().map(|v| v.value).sum(),
    );
    close(
        out.iter().map(|v| v.derivative).sum(),
        field.iter().map(|v| v.derivative).sum(),
    );
}

#[test]
fn discrete_translation_preserves_populations_after_relabelling_maxima() {
    let ctx = Ctx::new();
    let counts = [3, 4, 5];
    let g = grid(counts, [0.5, 1., 2.]);
    let rho: Vec<_> = (0..g.len())
        .map(|i| ((17 * i) % g.len() + 1) as f64)
        .collect();
    let sorted_populations = |rho: &[f64]| {
        let p = Partition::new(&ctx, &g, rho).unwrap();
        let mut pairs: Vec<_> = p
            .basins()
            .iter()
            .zip(integrate(&ctx, &p, rho))
            .map(|(b, population)| (b.maximum_density, population))
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        pairs
    };
    let expected = sorted_populations(&rho);
    for shift in [[1, 0, 0], [0, 3, 0], [0, 0, 4], [2, 1, 3]] {
        let mut moved = vec![0.; g.len()];
        for (i, &r) in rho.iter().enumerate() {
            let c = [i / 20, i / 5 % 4, i % 5];
            let c = [0, 1, 2].map(|a| (c[a] + shift[a]) % counts[a]);
            moved[(c[0] * 4 + c[1]) * 5 + c[2]] = r;
        }
        let actual = sorted_populations(&moved);
        assert_eq!(actual.len(), expected.len());
        for (actual, reference) in actual.iter().zip(&expected) {
            assert_eq!(actual.0.to_bits(), reference.0.to_bits());
            close(actual.1, reference.1);
        }
    }
}

#[test]
fn periodic_refinement_keeps_faces_volume_and_uniform_plateau_without_box_expansion() {
    let ctx = Ctx::new();
    let g = grid([3, 4, 5], [0.5, 1., 2.]);
    for divisions in [[1; 3], [2, 3, 4]] {
        let fine = g.subdivide(divisions).unwrap();
        assert!(fine.is_periodic());
        let rho = vec![1.; fine.len()];
        let p = Partition::new(&ctx, &fine, &rho).unwrap();
        assert_eq!(p.basins().len(), 1);
        assert_eq!(p.basins()[0].maximum_points, fine.len());
        assert!(!p.basins()[0].boundary_maximum);
        close(
            integrate(&ctx, &p, &rho)[0],
            g.len() as f64 * g.cell_volume(),
        );
        for (a, b) in fine
            .cell_bounds()
            .into_iter()
            .flatten()
            .zip(g.cell_bounds().into_iter().flatten())
        {
            close(a.as_bohr(), b.as_bohr());
        }
    }
    assert!(g.expanded([0; 3]).unwrap().is_periodic());
    assert!(g.expanded([1, 0, 0]).is_err());
    assert!(g.subdivide([0, 1, 1]).is_err());
    assert!(g.subdivide([usize::MAX, 1, 1]).is_err());
    assert!(Grid::periodic([Length::bohr(0.); 3], [Length::bohr(1.); 3], [1, 2, 2]).is_err());
}

#[test]
fn periodic_resources_failures_and_independent_concurrent_calls_preserve_owners_and_bits() {
    let g = grid([3, 4, 5], [0.5, 1., 2.]);
    let rho: Vec<_> = (0..g.len())
        .map(|i| ((17 * i) % g.len() + 1) as f64)
        .collect();
    let retained = bader::partition_bytes(g.len()).unwrap();
    let scratch = bader::integration_bytes::<f64>(g.len()).unwrap();
    let ctx = Ctx::new().with_memory_limit(retained + scratch);
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    assert_eq!(ctx.memory().used(), retained);
    let expected: Vec<_> = integrate(&ctx, &p, &rho)
        .into_iter()
        .map(f64::to_bits)
        .collect();
    let held = ctx.reserve_memory(1).unwrap();
    let mut out = vec![0.; p.basins().len()];
    assert_eq!(
        p.integrate_into(&ctx, &rho, &mut out).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), retained + 1);
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(
        p.integrate_into(&ctx, &rho, &mut out).unwrap_err().code(),
        "CANCELLED"
    );
    drop(p);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(retained - 1);
    assert_eq!(
        Partition::new(&short, &g, &rho).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let run = || {
        let ctx = Ctx::new();
        let p = Partition::new(&ctx, &g, &rho).unwrap();
        integrate(&ctx, &p, &rho)
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(run)).collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }
    let mut bad = rho.clone();
    bad[0] = f64::NAN;
    assert!(Partition::new(&Ctx::new(), &g, &bad).is_err());
    bad.fill(0.);
    assert!(Partition::new(&Ctx::new(), &g, &bad).is_err());
}
