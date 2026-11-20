//! Independent periodic image geometry, not a physical atomic-charge benchmark.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_props::bader::{
    self, Grid, Partition,
    association::{self, Assignment},
};

fn point(p: [f64; 3]) -> [Length; 3] {
    p.map(Length::bohr)
}

fn seam() -> (Grid, Vec<f64>, [[Length; 3]; 2]) {
    let grid = Grid::periodic(point([0.; 3]), point([1.; 3]), [6, 3, 3]).unwrap();
    let mut rho = vec![0.; grid.len()];
    rho[4] = 3.;
    rho[49] = 3.;
    rho[22] = 2.;
    (grid, rho, [point([-0.5, 1., 1.]), point([2., 1., 1.])])
}

#[test]
fn seam_plateau_all_samples_and_closed_radius_ties_keep_population_bits() {
    let (grid, rho, sites) = seam();
    let ctx = Ctx::new();
    let partition = Partition::new(&ctx, &grid, &rho).unwrap();
    let mut before = vec![0.; partition.basins().len()];
    partition.integrate_into(&ctx, &rho, &mut before).unwrap();
    let result = association::run(&ctx, &partition, &sites, Length::bohr(0.5)).unwrap();
    assert_eq!(result.site_basins, [Some(0), Some(1)]);
    assert_eq!(
        result.basins.iter().map(|r| r.site).collect::<Vec<_>>(),
        [Some(0), Some(1)]
    );
    assert_eq!(
        result
            .basins
            .iter()
            .map(|r| r.checked_points)
            .collect::<Vec<_>>(),
        [2, 1]
    );
    assert_eq!(result.sites, sites);
    assert_eq!(result.cell_lengths, point([6., 3., 3.]));
    let mut after = before.clone();
    partition.integrate_into(&ctx, &rho, &mut after).unwrap();
    assert_eq!(
        before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        after.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    drop(result);
    assert_eq!(
        ctx.memory().used(),
        bader::partition_bytes(grid.len()).unwrap()
    );
    drop(partition);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn every_maximum_sample_must_name_the_same_unique_site() {
    let (grid, rho, _) = seam();
    let ctx = Ctx::new();
    let partition = Partition::new(&ctx, &grid, &rho).unwrap();
    let outside =
        association::run(&ctx, &partition, &[point([0., 1., 1.])], Length::bohr(0.1)).unwrap();
    assert_eq!(outside.basins[0].checked_points, 2);
    assert_eq!(outside.basins[0].outside_points, 1);
    assert!(outside.basins[0].site.is_none());
    let mixed = association::run(
        &ctx,
        &partition,
        &[point([0., 1., 1.]), point([5., 1., 1.])],
        Length::bohr(0.1),
    )
    .unwrap();
    assert!(mixed.basins[0].inconsistent_sites);
    assert_eq!(mixed.basins[0].outside_points, 0);
    assert_eq!(mixed.basins[0].overlapping_points, 0);
    assert!(mixed.basins[0].site.is_none());
    let overlap = association::run(
        &ctx,
        &partition,
        &[point([-0.5, 1., 1.]); 2],
        Length::bohr(0.5),
    )
    .unwrap();
    assert_eq!(overlap.basins[0].overlapping_points, 2);
    assert!(overlap.basins[0].site.is_none());
}

#[test]
fn equivalent_supplied_sites_remain_distinct_and_multiple_maxima_are_unassigned() {
    let (grid, mut rho, _) = seam();
    rho[49] = 0.;
    let ctx = Ctx::new();
    let p = Partition::new(&ctx, &grid, &rho).unwrap();
    let equivalent = association::run(
        &ctx,
        &p,
        &[point([0., 1., 1.]), point([6., 1., 1.])],
        Length::bohr(0.1),
    )
    .unwrap();
    assert_eq!(equivalent.basins[0].overlapping_points, 1);
    assert!(equivalent.site_basins.iter().all(Option::is_none));
    let duplicate = association::run(&ctx, &p, &[point([1., 1., 1.])], Length::bohr(1.)).unwrap();
    assert_eq!(duplicate.basins.len(), 2);
    assert!(
        duplicate
            .basins
            .iter()
            .all(|r| r.multiple_maxima && r.site.is_none())
    );
    assert_eq!(duplicate.site_basins, [None]);
}

#[test]
fn rejected_plateau_still_reports_every_outside_and_overlapping_sample() {
    let grid = Grid::periodic(point([0.; 3]), point([1.; 3]), [3; 3]).unwrap();
    let rho = vec![1.; grid.len()];
    let ctx = Ctx::new();
    let p = Partition::new(&ctx, &grid, &rho).unwrap();
    let result = association::run(&ctx, &p, &[point([0.; 3]); 2], Length::bohr(0.1)).unwrap();
    assert_eq!(result.basins[0].checked_points, 27);
    assert_eq!(result.basins[0].outside_points, 26);
    assert_eq!(result.basins[0].overlapping_points, 1);
    assert!(result.basins[0].site.is_none());
}

// Enumerate 27 Cartesian images directly; do not reuse canonicalization,
// wrapping remainders or componentwise minimum-image distances.
fn enumerated_distance(point: [f64; 3], site: [f64; 3], lengths: [f64; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let shift = [x, y, z].map(f64::from);
                let d: [f64; 3] =
                    std::array::from_fn(|a| point[a] - site[a] - shift[a] * lengths[a]);
                best = best.min((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            }
        }
    }
    best
}

#[test]
fn anisotropic_periodic_association_agrees_with_independent_image_enumeration() {
    let grid = Grid::periodic(point([0.; 3]), point([0.5, 1., 2.]), [4, 5, 6]).unwrap();
    let rho: Vec<_> = (0..grid.len())
        .map(|i| ((17 * i) % grid.len() + 1) as f64)
        .collect();
    let sites = [[0., 0., 0.], [1., 2., 4.], [0.5, 3., 10.]];
    let ctx = Ctx::new();
    let p = Partition::new(&ctx, &grid, &rho).unwrap();
    for radius in [0.1, 0.6, 1.7, 4.] {
        let result = association::run(&ctx, &p, &sites.map(point), Length::bohr(radius)).unwrap();
        let mut candidates = vec![None; p.basins().len()];
        let mut records = vec![Assignment::default(); p.basins().len()];
        for (b, record) in records.iter_mut().enumerate() {
            record.representative = p.basins()[b].representative;
            let mut unique = Vec::new();
            for i in 0..grid.len() {
                if p.maximum_basin(i) != Some(b) {
                    continue;
                }
                record.checked_points += 1;
                let q = grid.point(i).unwrap().map(Length::as_bohr);
                let matching: Vec<_> = sites
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| enumerated_distance(q, **s, [2., 5., 12.]) <= radius)
                    .map(|(a, _)| a)
                    .collect();
                match matching.as_slice() {
                    [] => record.outside_points += 1,
                    [a] => unique.push(*a),
                    _ => record.overlapping_points += 1,
                }
            }
            unique.sort_unstable();
            unique.dedup();
            record.inconsistent_sites = unique.len() > 1;
            if unique.len() == 1 && record.outside_points + record.overlapping_points == 0 {
                candidates[b] = Some(unique[0]);
            }
        }
        for (b, record) in records.iter_mut().enumerate() {
            if let Some(site) = candidates[b] {
                record.multiple_maxima =
                    candidates.iter().filter(|&&a| a == Some(site)).count() > 1;
                if !record.multiple_maxima {
                    record.site = Some(site);
                }
            }
        }
        assert_eq!(result.basins, records);
    }
}

#[test]
fn lattice_images_origin_translation_and_length_scaling_preserve_labels() {
    let (grid, rho, sites) = seam();
    let ctx = Ctx::new();
    let p = Partition::new(&ctx, &grid, &rho).unwrap();
    let expected = association::run(&ctx, &p, &sites, Length::bohr(0.5))
        .unwrap()
        .basins
        .clone();
    for shifts in [[12., -9., 6.], [-18., 6., -12.]] {
        let moved =
            sites.map(|p| std::array::from_fn(|a| Length::bohr(p[a].as_bohr() + shifts[a])));
        assert_eq!(
            association::run(&ctx, &p, &moved, Length::bohr(0.5))
                .unwrap()
                .basins,
            expected
        );
    }
    for scale in [0.25, 2., 8.] {
        let origin = [100., -12., 8.];
        let moved_grid = Grid::periodic(point(origin), point([scale; 3]), [6, 3, 3]).unwrap();
        let moved_sites = sites
            .map(|p| std::array::from_fn(|a| Length::bohr(origin[a] + scale * p[a].as_bohr())));
        let moved = Partition::new(&ctx, &moved_grid, &rho).unwrap();
        assert_eq!(
            association::run(&ctx, &moved, &moved_sites, Length::bohr(0.5 * scale))
                .unwrap()
                .basins,
            expected
        );
    }
}

#[test]
fn exact_short_occupied_and_retained_result_memory_are_explicit() {
    let (grid, rho, sites) = seam();
    let base = bader::partition_bytes(grid.len()).unwrap();
    let extra = association::workspace_bytes(2, 2).unwrap();
    let ctx = Ctx::new().with_memory_limit(base + extra);
    let p = Partition::new(&ctx, &grid, &rho).unwrap();
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        association::run(&ctx, &p, &sites, Length::bohr(0.5))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let result = association::run(&ctx, &p, &sites, Length::bohr(0.5)).unwrap();
    assert_eq!(ctx.memory().used(), base + extra);
    drop(p);
    assert_eq!(ctx.memory().used(), extra);
    assert_eq!(result.site_basins, [Some(0), Some(1)]);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(base + extra - 1);
    let p = Partition::new(&short, &grid, &rho).unwrap();
    assert_eq!(
        association::run(&short, &p, &sites, Length::bohr(0.5))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), base);
}

#[test]
fn malformed_domains_nonperiodic_and_foreign_contexts_are_refused() {
    let (grid, rho, sites) = seam();
    let ctx = Ctx::new();
    let p = Partition::new(&ctx, &grid, &rho).unwrap();
    for radius in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(association::run(&ctx, &p, &sites, Length::bohr(radius)).is_err());
    }
    for bad in [
        vec![],
        vec![point([0.; 3]); 129],
        vec![point([f64::NAN, 0., 0.])],
        vec![point([f64::INFINITY, 0., 0.])],
    ] {
        assert!(association::run(&ctx, &p, &bad, Length::bohr(1.)).is_err());
    }
    assert!(association::run(&Ctx::new(), &p, &sites, Length::bohr(1.)).is_err());
    let closed = Grid::new(point([0.; 3]), point([1.; 3]), grid.counts()).unwrap();
    let finite = Partition::new(&ctx, &closed, &rho).unwrap();
    assert!(association::run(&ctx, &finite, &sites, Length::bohr(1.)).is_err());
    for counts in [
        (0, 1),
        (bader::MAX_POINTS + 1, 1),
        (1, 0),
        (1, 129),
        (usize::MAX, 128),
    ] {
        assert!(association::workspace_bytes(counts.0, counts.1).is_err());
    }
    assert_eq!(
        ctx.memory().used(),
        2 * bader::partition_bytes(grid.len()).unwrap()
    );
}

#[test]
fn entry_and_final_progress_cancellation_leave_the_partition_owner_intact() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        ctx: Ctx,
        final_point: u64,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("bader_association") && p.iteration == Some(self.final_point) {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    for at_end in [false, true] {
        let (grid, rho, sites) = seam();
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            final_point: if at_end { grid.len() as u64 } else { 0 },
        }));
        let p = Partition::new(&live, &grid, &rho).unwrap();
        assert_eq!(
            association::run(&live, &p, &sites, Length::bohr(0.5))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(
            live.memory().used(),
            bader::partition_bytes(grid.len()).unwrap()
        );
        assert_eq!(
            association::run(&live, &p, &sites, Length::bohr(0.5))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        drop(p);
        assert_eq!(live.memory().used(), 0);
    }
}

#[test]
fn maximum_sites_two_sample_axes_and_worker_identity_preserve_evidence() {
    let once = || {
        let grid = Grid::periodic(point([0.; 3]), point([1.; 3]), [2; 3]).unwrap();
        let rho = vec![1.; 8];
        let ctx = Ctx::new();
        let p = Partition::new(&ctx, &grid, &rho).unwrap();
        let sites = vec![point([0.; 3]); 128];
        let result = association::run(&ctx, &p, &sites, Length::bohr(10.)).unwrap();
        assert_eq!(result.basins[0].overlapping_points, 8);
        assert!(result.site_basins.iter().all(Option::is_none));
        let records = result.basins.clone();
        drop(result);
        drop(p);
        assert_eq!(ctx.memory().used(), 0);
        records
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }
    assert!(association::workspace_bytes(bader::MAX_POINTS, 128).unwrap() > 0);
}
