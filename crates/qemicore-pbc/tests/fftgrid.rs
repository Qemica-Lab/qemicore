//! Cutoff completeness, reciprocal layout, sampling and planning contracts.
use qemicore_common::{
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_pbc::{Lattice, fftgrid::Grid};

fn lattice(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|r| r.map(Length::bohr))).unwrap()
}
fn cube() -> Lattice {
    let t = std::f64::consts::TAU;
    lattice([[t, 0., 0.], [0., t, 0.], [0., 0., t]])
}
fn plan(cell: Lattice, e: f64) -> Grid {
    Grid::from_cutoff(&Ctx::new(), cell, Energy::hartree(e)).unwrap()
}
fn smooth(mut n: u32) -> bool {
    for p in [2, 3, 5] {
        while n.is_multiple_of(p) {
            n /= p;
        }
    }
    n == 1
}
fn energy(cell: Lattice, n: [i32; 3]) -> f64 {
    let b = cell.reciprocal_vectors();
    let g: [f64; 3] = std::array::from_fn(|i| {
        (f64::from(n[0]) * b[0][i] + f64::from(n[1]) * b[1][i]) + f64::from(n[2]) * b[2][i]
    });
    0.5 * ((g[0] * g[0] + g[1] * g[1]) + g[2] * g[2])
}

#[test]
fn zero_cutoff_and_signed_zero_have_constant_only_identity() {
    let g = plan(cube(), 0.);
    assert_eq!(g.dimensions(), [1; 3]);
    assert_eq!(g.point_count(), 1);
    assert_eq!(g.frequency(0).unwrap(), [0; 3]);
    assert_eq!(g.fractional(0).unwrap().map(f64::to_bits), [0; 3]);
    assert_eq!(g.kinetic_energy(0).unwrap().as_hartree().to_bits(), 0);
    assert_eq!(
        g.content_hash(&Ctx::new()).unwrap(),
        plan(cube(), -0.).content_hash(&Ctx::new()).unwrap()
    );
}

#[test]
fn dimensions_are_the_smallest_smooth_sizes_above_conservative_bounds() {
    for cutoff in [0.01, 0.4, 1., 2., 5., 10., 37., 100., 1000.] {
        let g = plan(cube(), cutoff);
        for (n, b) in g.dimensions().into_iter().zip(g.integer_bounds()) {
            assert!(n > 2 * b && smooth(n));
            assert!(
                !(2 * b + 1..n).any(smooth),
                "no smaller smooth size should exist"
            );
        }
    }
}

#[test]
fn canonical_frequency_and_flat_index_are_bijective_for_odd_and_even_axes() {
    let g = plan(lattice([[4., 0., 0.], [0., 5., 0.], [0., 0., 10.]]), 10.);
    assert!(g.dimensions().iter().any(|n| n % 2 == 0));
    assert!(g.dimensions().iter().any(|n| n % 2 == 1));
    for i in 0..g.point_count() {
        let f = g.frequency(i).unwrap();
        assert_eq!(g.index_of(f).unwrap(), i);
        let r = g.fractional(i).unwrap();
        assert!(r.iter().all(|v| (0.0..1.0).contains(v)));
    }
    for (i, n) in g.dimensions().into_iter().enumerate() {
        let mut f = [0; 3];
        f[i] = -i64::from(n / 2);
        assert!(g.index_of(f).is_ok());
        f[i] = i64::from((n - 1) / 2) + 1;
        assert!(g.index_of(f).is_err());
        f[i] = -i64::from(n / 2) - 1;
        assert!(g.index_of(f).is_err());
    }
}

#[test]
fn skew_left_handed_and_rotated_cells_include_every_cutoff_mode() {
    let cells = [
        cube(),
        lattice([[3., 0., 0.], [2.5, 1., 0.], [0.7, 0.2, 4.]]),
        lattice([[0., 3., 0.], [2., 1., 0.], [0., 0., 5.]]),
        lattice([[3., 4., 0.], [-4., 3., 0.], [0., 0., 5.]]),
    ];
    for c in cells {
        let g = plan(c, 12.);
        let mut inside = 0;
        for x in -15..=15 {
            for y in -15..=15 {
                for z in -15..=15 {
                    let n = [x, y, z];
                    let e = energy(c, n);
                    if e <= 12. {
                        inside += 1;
                        let i = g.index_of(n.map(i64::from)).unwrap();
                        assert!((g.kinetic_energy(i).unwrap().as_hartree() - e).abs() < 1e-12);
                    }
                }
            }
        }
        assert!(inside > 1);
    }
}

#[test]
fn cutoff_boundary_pairs_never_share_the_nyquist_slot() {
    let g = plan(cube(), 2.);
    let a = g.index_of([2, 0, 0]).unwrap();
    let b = g.index_of([-2, 0, 0]).unwrap();
    assert_ne!(a, b);
    assert!((g.kinetic_energy(a).unwrap().as_hartree() - 2.).abs() < 1e-12);
    assert!(
        g.kinetic_energy(g.index_of([2, 2, 2]).unwrap())
            .unwrap()
            .as_hartree()
            > 2.
    );
}

#[test]
fn sampled_cutoff_modes_are_orthogonal_without_a_transform_library() {
    let g = plan(cube(), 2.);
    // Different cutoff modes must not alias on the planned real-space grid.
    let mut real = 0.;
    let mut imag = 0.;
    for i in 0..g.point_count() {
        let r = g.fractional(i).unwrap();
        let (s, c) = (std::f64::consts::TAU * 4. * r[0]).sin_cos();
        real += c;
        imag += s;
    }
    assert!(real.abs() < 1e-12 && imag.abs() < 1e-12);
}

#[test]
fn explicit_fourfold_density_cutoff_represents_wavefunction_differences() {
    let c = lattice([[4., 0., 0.], [2., 4., 0.], [0., 1., 5.]]);
    let e = 3.;
    let g = plan(c, 4. * e);
    let mut waves = Vec::new();
    for x in -5..=5 {
        for y in -5..=5 {
            for z in -5..=5 {
                if energy(c, [x, y, z]) <= e {
                    waves.push([x, y, z]);
                }
            }
        }
    }
    for a in &waves {
        for b in &waves {
            let diff = std::array::from_fn(|i| a[i] - b[i]);
            assert!(energy(c, diff) <= 4. * e + 1e-12);
            assert!(g.index_of(diff.map(i64::from)).is_ok());
        }
    }
}

#[test]
fn large_plans_do_not_allocate_fields_and_storage_estimates_are_checked() {
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let g = Grid::from_cutoff(&ctx, cube(), Energy::hartree(100_000.)).unwrap();
    assert!(g.complex_storage_bytes(1).unwrap() > 1 << 20);
    assert_eq!(g.complex_storage_bytes(0).unwrap(), 0);
    assert!(g.complex_storage_bytes(u64::MAX).is_err());
    assert_eq!(
        g.complex_storage_bytes(3).unwrap(),
        g.point_count() as u64 * 48
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        ctx.memory()
            .reserve(g.complex_storage_bytes(1).unwrap())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_cutoffs_indices_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    for e in [-1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            Grid::from_cutoff(&ctx, cube(), Energy::hartree(e))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        Grid::from_cutoff(&ctx, cube(), Energy::hartree(f64::MAX))
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let g = plan(cube(), 1.);
    assert!(g.frequency(g.point_count()).is_err());
    assert!(g.fractional(usize::MAX).is_err());
    assert!(g.index_of([i64::MIN, 0, 0]).is_err());
    assert!(g.index_of([i64::MAX, 0, 0]).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        Grid::from_cutoff(&ctx, cube(), Energy::hartree(1.))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(g.to_json(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(g.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
}

#[test]
fn metadata_identity_and_serialization_obey_resource_and_thread_contracts() {
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let g = plan(cube(), 1.);
    let json = g.to_json(&ctx).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["schema"], "fftgrid/0.1");
    assert_eq!(value["cutoff_hartree"], 1.);
    assert_eq!(value["point_count"], g.point_count());
    let expected = g.content_hash(&ctx).unwrap();
    assert_ne!(expected, plan(cube(), 1.1).content_hash(&ctx).unwrap());
    for n in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| plan(cube(), 1.).content_hash(&ctx).unwrap()),
            expected
        );
    }
    ctx.memory().reserve(1 << 20).unwrap();
    // Fixed-size metadata is below the shared reservation accounting threshold;
    // unlike the actual field arrays, it remains usable at a full field budget.
    assert_eq!(g.to_json(&ctx).unwrap(), json);
    assert_eq!(g.content_hash(&ctx).unwrap(), expected);
    assert_eq!(ctx.memory().used(), 1 << 20);
    ctx.memory().release(1 << 20);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_fft_uses_grid_frequency_and_fractional_layout_in_skew_cells() {
    use qemicore_tensor::fft::Direction;
    let ctx = Ctx::new();
    for cell in [
        cube(),
        lattice([[4., 0., 0.], [1., 5., 0.], [0., 2., -10.]]),
    ] {
        let g = plan(cell, 10.);
        let p = g.fft_plan().unwrap();
        assert_eq!(p.dimensions(), g.dimensions().map(|n| n as usize));
        assert_eq!(p.point_count(), g.point_count());
        // Include an even-axis negative Nyquist where present, as well as an
        // ordinary signed reciprocal mode. No cell metric enters the DFT phase.
        let edge = g.dimensions().map(|n| -i64::from(n / 2));
        for frequency in [[1, -1, 0], edge] {
            let values: Vec<_> = (0..g.point_count())
                .map(|i| {
                    let r = g.fractional(i).unwrap();
                    let cycles = (0..3).fold(0., |s, a| s + frequency[a] as f64 * r[a]);
                    let (s, c) = (std::f64::consts::TAU * cycles).sin_cos();
                    [c, s]
                })
                .collect();
            let result = p.transform(&ctx, &values, Direction::Forward).unwrap();
            let occupied = g.index_of(frequency).unwrap();
            for (i, &[re, im]) in result.values().iter().enumerate() {
                let expected = if i == occupied {
                    g.point_count() as f64
                } else {
                    0.
                };
                assert!((re - expected).abs() < 2e-10 && im.abs() < 2e-10);
            }
            let restored = p
                .transform(&ctx, result.values(), Direction::Inverse)
                .unwrap();
            for (a, b) in restored.values().iter().zip(&values) {
                assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn native_fft_keeps_outside_sphere_box_modes_and_constant_only_grid() {
    use qemicore_tensor::fft::Direction;
    let ctx = Ctx::new();
    let g = plan(cube(), 2.);
    let p = g.fft_plan().unwrap();
    let i = g.index_of([2, 2, 2]).unwrap();
    assert!(g.kinetic_energy(i).unwrap().as_hartree() > g.cutoff().as_hartree());
    let mut spectrum = vec![[0.; 2]; g.point_count()];
    spectrum[i] = [3., -2.];
    let field = p.transform(&ctx, &spectrum, Direction::Inverse).unwrap();
    let back = p
        .transform(&ctx, field.values(), Direction::Forward)
        .unwrap();
    for (a, b) in back.values().iter().zip(&spectrum) {
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    }
    let zero = plan(cube(), 0.).fft_plan().unwrap();
    for dir in [Direction::Forward, Direction::Inverse] {
        assert_eq!(
            zero.transform(&ctx, &[[3., -2.]], dir).unwrap().values(),
            &[[3., -2.]]
        );
    }
}

#[test]
fn native_fft_large_box_refusal_does_not_change_grid_planning_or_hash() {
    let ctx = Ctx::new();
    let g = plan(cube(), 100_000.);
    let before = g.content_hash(&ctx).unwrap();
    assert_eq!(g.fft_plan().unwrap_err().code(), "UNSUPPORTED");
    assert_eq!(g.content_hash(&ctx).unwrap(), before);
    assert_eq!(ctx.memory().used(), 0);
}
