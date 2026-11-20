//! Independent Bravais flux oracles and native geometry/ownership integration.
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::Length,
};
use qemicore_props::bader::{
    self, Grid, Partition, association,
    periodic::{self, Convention, Density, Site, convergence},
};
use qemicore_tensor::{basis::Basis, dense::Matrix};

fn lengths(v: [f64; 3]) -> [Length; 3] {
    v.map(Length::bohr)
}
fn grid(ctx: &Ctx, steps: [[f64; 3]; 3], counts: [usize; 3]) -> Grid {
    Grid::bravais(ctx, lengths([0.; 3]), steps.map(lengths), counts).unwrap()
}
fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 4e-11 * (1. + a.abs() + b.abs()),
        "{a} vs {b}"
    );
}
fn integrate(ctx: &Ctx, p: &Partition<'_, '_>, field: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; p.basins().len()];
    p.integrate_into(ctx, field, &mut out).unwrap();
    out
}

fn stencil(bcc: bool) -> Vec<([i32; 3], f64)> {
    let mut positive = vec![([1, 0, 0], 1.), ([0, 1, 0], 1.), ([0, 0, 1], 1.)];
    if bcc {
        positive.extend([
            ([1, 1, 1], 1.),
            ([1, 1, 0], 1. / 3.),
            ([1, 0, 1], 1. / 3.),
            ([0, 1, 1], 1. / 3.),
        ]);
    } else {
        positive.extend([([1, -1, 0], 1.), ([1, 0, -1], 1.), ([0, 1, -1], 1.)]);
    }
    positive
        .into_iter()
        .flat_map(|(o, w)| [(o, w), (o.map(|x| -x), w)])
        .collect()
}

// Independent descending forward recurrence with analytic FCC/BCC face metrics,
// not production face enumeration or the production reverse propagation.
fn oracle(counts: [usize; 3], rho: &[f64], bcc: bool) -> (Vec<usize>, Vec<Vec<f64>>) {
    let stencil = stencil(bcc);
    let edges = |i: usize| {
        let c = [
            i / (counts[1] * counts[2]),
            i / counts[2] % counts[1],
            i % counts[2],
        ];
        stencil
            .iter()
            .filter_map(|(o, w)| {
                let d: [usize; 3] = std::array::from_fn(|a| {
                    usize::try_from(
                        (i32::try_from(c[a]).unwrap() + o[a])
                            .rem_euclid(i32::try_from(counts[a]).unwrap()),
                    )
                    .unwrap()
                });
                let j = (d[0] * counts[1] + d[1]) * counts[2] + d[2];
                (rho[j] > rho[i]).then_some((j, (rho[j] - rho[i]) * w))
            })
            .collect::<Vec<_>>()
    };
    let maxima: Vec<_> = (0..rho.len()).filter(|&i| edges(i).is_empty()).collect();
    let mut weights = vec![vec![0.; maxima.len()]; rho.len()];
    let mut order: Vec<_> = (0..rho.len()).collect();
    order.sort_by(|&a, &b| rho[b].total_cmp(&rho[a]));
    for i in order {
        let e = edges(i);
        if e.is_empty() {
            weights[i][maxima.binary_search(&i).unwrap()] = 1.;
        } else {
            let total: f64 = e.iter().map(|(_, w)| w).sum();
            for (j, w) in e {
                let source = weights[j].clone();
                for (target, value) in weights[i].iter_mut().zip(source) {
                    *target += w / total * value;
                }
            }
        }
    }
    (maxima, weights)
}

#[test]
fn every_point_weight_matches_analytic_fcc_and_bcc_forward_recurrence() {
    let ctx = Ctx::new();
    for (bcc, vectors) in [
        (false, [[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]]),
        (true, [[-1., 1., 1.], [1., -1., 1.], [1., 1., -1.]]),
    ] {
        for counts in [[2, 3, 4], [3, 4, 5]] {
            let g = grid(&ctx, vectors, counts);
            let rho: Vec<_> = (0..g.len())
                .map(|i| ((17 * i) % g.len() + 1) as f64)
                .collect();
            let (maxima, weights) = oracle(counts, &rho, bcc);
            let p = Partition::new(&ctx, &g, &rho).unwrap();
            assert_eq!(p.method(), bader::BRAVAIS_METHOD);
            assert_eq!(
                p.basins()
                    .iter()
                    .map(|b| b.representative)
                    .collect::<Vec<_>>(),
                maxima
            );
            assert!(p.basins().iter().all(|b| !b.boundary_maximum));
            for (i, expected) in weights.iter().enumerate() {
                let mut field = vec![0.; g.len()];
                field[i] = 1.;
                let actual = integrate(&ctx, &p, &field);
                for (&a, &b) in actual.iter().zip(expected) {
                    near(a, g.cell_volume() * b);
                }
                near(actual.iter().sum(), g.cell_volume());
            }
            near(
                integrate(&ctx, &p, &rho).iter().sum(),
                rho.iter().sum::<f64>() * g.cell_volume(),
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn skew_neighbor_plateaus_and_actual_periodic_images_preserve_assignments() {
    let ctx = Ctx::new();
    let g = grid(
        &ctx,
        [[1., 0., 0.], [0.5, 3_f64.sqrt() / 2., 0.], [0., 0., 1.]],
        [2, 2, 2],
    );
    let mut rho = vec![1.; g.len()];
    rho[0] = 3.;
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    let cell = g.bravais_cell().unwrap().lattice();
    let site = cell.cartesian([0.49, 0.49, 0.]).unwrap();
    let sites = [lengths([site.x, site.y, site.z])];
    // Fractional rounding gives 1.697...; the actual closest image is 1.0006...
    let r = association::run(&ctx, &p, &sites, Length::bohr(1.1)).unwrap();
    assert_eq!(r.method(), association::BRAVAIS_METHOD);
    assert_eq!(r.site_basins, [Some(0)]);
    assert_eq!(r.cell_vectors.unwrap(), cell.vectors_bohr().map(lengths));
    let t = cell.cartesian([7., -3., 2.]).unwrap();
    let shifted = [lengths([site.x + t.x, site.y + t.y, site.z + t.z])];
    let moved = association::run(&ctx, &p, &shifted, Length::bohr(1.1)).unwrap();
    assert_eq!(r.basins, moved.basins);
    let ambiguous = association::run(&ctx, &p, &[sites[0], shifted[0]], Length::bohr(1.1)).unwrap();
    assert_eq!(ambiguous.site_basins, [None, None]);
    assert_eq!(ambiguous.basins[0].overlapping_points, 1);
    let fcc = grid(&ctx, [[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]], [3, 3, 3]);
    let mut rho = vec![1.; fcc.len()];
    rho[9] = 3.;
    rho[3] = 3.;
    let plateau = Partition::new(&ctx, &fcc, &rho).unwrap();
    assert_eq!(plateau.basins().len(), 1);
    assert_eq!(plateau.basins()[0].maximum_points, 2); // joined by the e0-e1 face
    near(
        integrate(&ctx, &plateau, &rho)[0],
        rho.iter().sum::<f64>() * fcc.cell_volume(),
    );
}

#[test]
fn geometry_ownership_uniform_and_anisotropic_refinement_and_refusals_are_explicit() {
    let v = [[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]];
    let ctx = Ctx::new().with_memory_limit(bader::BRAVAIS_WORKSPACE_BYTES);
    let g = grid(&ctx, v, [3; 3]);
    assert_eq!(ctx.memory().used(), bader::BRAVAIS_RETAINED_BYTES);
    let clone = g.clone();
    let fine = g.subdivide([2; 3]).unwrap();
    assert_eq!(ctx.memory().used(), bader::BRAVAIS_RETAINED_BYTES);
    assert_eq!(
        g.bravais_cell().unwrap().lattice(),
        fine.bravais_cell().unwrap().lattice()
    );
    near(fine.cell_volume() * 8., g.cell_volume());
    for a in 0..3 {
        near(
            fine.cell_bounds()[0][a].as_bohr(),
            g.cell_bounds()[0][a].as_bohr(),
        );
        near(
            fine.cell_bounds()[1][a].as_bohr(),
            g.cell_bounds()[1][a].as_bohr(),
        );
    }
    assert!(g.subdivide([2, 1, 1]).is_err());
    assert!(g.expanded([1, 0, 0]).is_err());
    assert!(g.subdivide([0; 3]).is_err());
    drop((g, clone));
    assert_eq!(ctx.memory().used(), bader::BRAVAIS_RETAINED_BYTES);
    drop(fine);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        Grid::bravais(&ctx, lengths([0.; 3]), v.map(lengths), [3; 3])
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bader::BRAVAIS_WORKSPACE_BYTES - 1);
    assert!(Grid::bravais(&short, lengths([0.; 3]), v.map(lengths), [3; 3]).is_err());
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new();
    let g = grid(&ctx, v, [3; 3]);
    let anisotropic = g.subdivide_with_ctx(&ctx, [2, 3, 1]).unwrap();
    assert_eq!(anisotropic.counts(), [6, 9, 3]);
    near(anisotropic.cell_volume() * 6., g.cell_volume());
    assert_eq!(ctx.memory().used(), 2 * bader::BRAVAIS_RETAINED_BYTES);
    ctx.cancel_token().cancel();
    assert!(g.subdivide_with_ctx(&ctx, [1; 3]).is_err());
    assert!(Grid::bravais(&ctx, lengths([0.; 3]), v.map(lengths), [3; 3]).is_err());
    drop((g, anisotropic));
    assert_eq!(ctx.memory().used(), 0);
}

struct Constant(f64);
impl Basis for Constant {
    type Value = f64;
    fn dimension(&self) -> usize {
        1
    }
    fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&self.0, "constant Bravais test/1")
    }
    fn evaluate_point(
        &self,
        _: &Ctx,
        _: [Length; 3],
        out: &mut [f64],
        _: Option<&mut [f64]>,
    ) -> Result<()> {
        out[0] = 1. / self.0.sqrt();
        Ok(())
    }
}

#[test]
fn supplied_density_and_every_refinement_phase_use_actual_skew_cell_geometry() {
    let ctx = Ctx::new();
    let g = grid(&ctx, [[1., 0., 0.], [0.5, 1., 0.], [0.2, 0.3, 1.]], [3; 3]);
    let volume = g.cell_volume() * g.len() as f64;
    let basis = Constant(volume);
    let mut p = Matrix::square(1);
    p.set(0, 0, 2.);
    let sites = [Site {
        position: lengths([0.; 3]),
        reference_charge: 3.,
    }];
    let settings = convergence::Settings {
        radius: Length::bohr(100.),
        convention: Convention::ValenceOnly,
        population_tolerance: 1e-10,
        count_tolerance: 1e-10,
        volume_tolerance_bohr3: 1e-10,
        expected_electrons: 2.,
        expected_spin: None,
        max_rounds: 2,
        consecutive_rounds: 2,
    };
    let r = convergence::run(&ctx, &basis, Density::Total(&p), &g, &sites, settings).unwrap();
    assert_eq!(r.method, convergence::BRAVAIS_METHOD);
    assert_eq!(r.data.method(), periodic::BRAVAIS_METHOD);
    assert_eq!(r.stop, convergence::Stop::Converged);
    assert_eq!(r.history.len(), 2);
    for (round, h) in r.history.iter().enumerate() {
        for s in &h.samples {
            let factor = f64::from(1 << (round + usize::from(s.refined)));
            let steps = s.steps.unwrap().map(|v| v.map(Length::as_bohr));
            for (step, initial) in steps.iter().zip(g.steps_bohr()) {
                for (&x, y) in step.iter().zip(initial) {
                    near(x * factor, y);
                }
            }
            for (b, origin) in s.origin.iter().enumerate() {
                near(
                    origin.as_bohr(),
                    (0..3)
                        .filter(|a| s.phase_mask & (1 << a) != 0)
                        .map(|a| steps[a][b] / 2.)
                        .sum(),
                );
            }
            near(s.charges[0].unwrap(), 1.);
            near(s.volumes_bohr3[0].unwrap(), volume);
            near(s.electron_difference, 0.);
            near(s.volume_difference_bohr3, 0.);
        }
    }
    assert_eq!(
        r.data.grid.bravais_cell().unwrap().lattice(),
        g.bravais_cell().unwrap().lattice()
    );
    drop(g);
    assert!(ctx.memory().used() > bader::BRAVAIS_RETAINED_BYTES);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn bravais_collinear_convergence_quote_includes_all_nonborrowed_owners() {
    let steps = [[1., 0., 0.], [0.5, 1., 0.], [0.2, 0.3, 1.]];
    let probe_ctx = Ctx::new();
    let probe = grid(&probe_ctx, steps, [3; 3]);
    let settings = convergence::Settings {
        radius: Length::bohr(100.),
        convention: Convention::AllElectron,
        population_tolerance: 1e-10,
        count_tolerance: 1e-10,
        volume_tolerance_bohr3: 1e-10,
        expected_electrons: 2.5,
        expected_spin: Some(1.5),
        max_rounds: 1,
        consecutive_rounds: 1,
    };
    let quote = convergence::workspace_bytes::<f64>(&probe, 1, 1, settings).unwrap();
    drop(probe);
    assert_eq!(probe_ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(quote + bader::BRAVAIS_RETAINED_BYTES);
    let g = grid(&ctx, steps, [3; 3]);
    let basis = Constant(g.cell_volume() * g.len() as f64);
    let mut alpha = Matrix::square(1);
    alpha.set(0, 0, 2.);
    let mut beta = Matrix::square(1);
    beta.set(0, 0, 0.5);
    let sites = [Site {
        position: lengths([0.; 3]),
        reference_charge: 3.,
    }];
    let density = Density::Collinear {
        alpha: &alpha,
        beta: &beta,
    };
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        convergence::run(&ctx, &basis, density, &g, &sites, settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let r = convergence::run(&ctx, &basis, density, &g, &sites, settings).unwrap();
    assert_eq!(r.stop, convergence::Stop::Converged);
    near(r.data.electrons, 2.5);
    near(r.data.spin.unwrap(), 1.5);
    near(r.data.charges[0].unwrap(), 0.5);
    near(r.data.spins.as_ref().unwrap()[0].unwrap(), 1.5);
    near(r.data.spin_partition_difference.unwrap(), 0.);
    drop(r);
    assert_eq!(ctx.memory().used(), bader::BRAVAIS_RETAINED_BYTES);
    ctx.cancel_token().cancel();
    assert_eq!(
        convergence::run(&ctx, &basis, density, &g, &sites, settings)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    drop(g);
    assert_eq!(ctx.memory().used(), 0);
}
