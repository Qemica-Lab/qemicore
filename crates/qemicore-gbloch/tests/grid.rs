//! The cell quadrature on its own: the partition against a brute-force sum
//! over every image, and the quadrature against closed forms.

mod common;

use std::f64::consts::PI;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::Cell;
use qemicore_gbloch::grid::{self, Grid, GridSettings, Partition, TRANSITION};

fn settings(radial: usize, angular_degree: u32) -> GridSettings {
    GridSettings {
        radial,
        angular_degree,
        prune: true,
    }
}

/// A deterministic stream of numbers in `[0, 1)`.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn combine(vectors: [[f64; 3]; 3], n: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|c| n[0] * vectors[0][c] + n[1] * vectors[1][c] + n[2] * vectors[2][c])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `Σ_T exp(−α |r − c − T|²)` over every `T` whose term exceeds `e⁻³²`.
#[allow(clippy::cast_possible_truncation)] // A handful of cells either way.
fn periodic_gaussian(v: [[f64; 3]; 3], centre: [f64; 3], alpha: f64, r: [f64; 3]) -> f64 {
    let normal = cross(v[1], v[2]);
    let volume = v[0][0] * normal[0] + v[0][1] * normal[1] + v[0][2] * normal[2];
    let dual = [normal, cross(v[2], v[0]), cross(v[0], v[1])].map(|d| d.map(|x| x / volume));
    let reach = (32.0 / alpha).sqrt();
    let d = [0, 1, 2].map(|c| r[c] - centre[c]);
    let mut range = [(0_i32, 0_i32); 3];
    for (slot, w) in range.iter_mut().zip(&dual) {
        let mid = d[0] * w[0] + d[1] * w[1] + d[2] * w[2];
        let half = reach * (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        *slot = ((mid - half).floor() as i32, (mid + half).ceil() as i32);
    }
    let mut acc = 0.0;
    for i in range[0].0..=range[0].1 {
        for j in range[1].0..=range[1].1 {
            for k in range[2].0..=range[2].1 {
                let t = combine(v, [f64::from(i), f64::from(j), f64::from(k)]);
                let e = [0, 1, 2].map(|c| d[c] - t[c]);
                acc += (-alpha * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2])).exp();
            }
        }
    }
    acc
}

fn integrate(grid: &Grid, f: impl Fn([f64; 3]) -> f64) -> f64 {
    let values: Vec<f64> = grid.points.iter().map(|&p| f(p)).collect();
    grid.integrate(&values)
}

/// At arbitrary points the weight of an atom is its cell function over the
/// sum of the cell functions of *every* atom within the support radius,
/// enumerated here by brute force, and the weights of all images of all
/// atoms sum to one. The module finds the same denominator from the atoms
/// within `κ r_min` of the point alone; this is the check of that derivation.
#[test]
fn the_weights_of_all_images_sum_to_one() {
    let ctx = Ctx::new();
    let atoms = h2_he();
    let crystal = crystal(SKEW, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let partition = Partition::new(&ctx, &cell).expect("partition");
    let kappa = (1.0 + TRANSITION) / (1.0 - TRANSITION);
    assert!((partition.range() - 2.0 * partition.support() / (kappa * 0.36)).abs() < 1e-12);
    println!(
        "support {:.2} Bohr, neighbour range {:.2} Bohr, {} neighbours",
        partition.support(),
        partition.range(),
        partition.neighbours()
    );

    let mut stream = Stream(7);
    let (mut worst_sum, mut worst_share, mut shared) = (0.0_f64, 0.0_f64, 0);
    for _ in 0..60 {
        let point = combine(SKEW, [stream.next(), stream.next(), stream.next()]);
        // Every image whose support could reach the point.
        let n = 8_i32;
        let mut images = Vec::new();
        let mut total = 0.0;
        for i in -n..=n {
            for j in -n..=n {
                for k in -n..=n {
                    let t = combine(SKEW, [f64::from(i), f64::from(j), f64::from(k)]);
                    for atom in 0..atoms.len() {
                        let value = partition.cell_function(atom, t, point);
                        if value != 0.0 {
                            images.push((atom, t, value));
                            total += value;
                        }
                    }
                }
            }
        }
        assert!(total > 0.0);
        if images.len() > 1 {
            shared += 1;
        }
        let mut sum = 0.0;
        for &(atom, t, value) in &images {
            // The weight of the image at `point` is the weight of the cell
            // atom at the point carried back by the translation.
            let back = [0, 1, 2].map(|c| point[c] - t[c]);
            let weight = partition.weight(atom, back).expect("weight");
            worst_share = worst_share.max((weight - value / total).abs());
            sum += weight;
        }
        worst_sum = worst_sum.max((sum - 1.0).abs());
    }
    println!(
        "partition: |Σw − 1| ≤ {worst_sum:.1e}, |w − P/ΣP| ≤ {worst_share:.1e}, {shared} of 60 points shared"
    );
    assert!(shared > 30, "the points do not test the overlap regions");
    assert!(worst_sum < 1e-13, "{worst_sum:e}");
    assert!(worst_share < 1e-13, "{worst_share:e}");
}

/// The cell volume and the integral of a lattice sum of Gaussians, which is
/// `(π/α)^{3/2}` wherever the Gaussian sits, on three angular levels.
///
/// Measured (relative errors, sixty radial shells, pruned):
///
/// | degree | points | volume | on He, α 1.5 | on H, α 0.4 | off every atom, α 0.8 |
/// |---|---|---|---|---|---|
/// | 17 | 8262 | 7.5e-4 | 3.5e-6 | 3.6e-4 | 4.2e-4 |
/// | 29 | 22928 | 6.2e-5 | 9.7e-8 | 5.8e-5 | 4.6e-4 |
/// | 41 | 44948 | 4.2e-6 | 2.7e-8 | 1.5e-6 | 1.2e-4 |
///
/// The weak cases are the ones with weight between the atoms: the constant,
/// a diffuse function and one centred off every atom (whose error is not
/// even monotonic). Their integrand on each atomic grid is the partition
/// weight itself, a fuzzy polyhedron with a face for every neighbour, and it
/// is the angular rule that has to resolve it: at degree 29, doubling the
/// radial shells or switching the pruning off moved none of these numbers.
/// A compact function on an atom is three orders better.
#[test]
fn the_quadrature_integrates_periodic_functions_and_converges() {
    let ctx = Ctx::new();
    let atoms = h2_he();
    let crystal = crystal(SKEW, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let volume = cell.volume();
    let exact = |alpha: f64| (PI / alpha).powf(1.5);
    let cases = [
        ("on He α=1.5", atoms[2].1, 1.5),
        ("on H α=0.4", atoms[0].1, 0.4),
        ("off-atom α=0.8", [2.1, 0.4, 4.4], 0.8),
    ];
    let mut table = Vec::new();
    for degree in [17, 29, 41] {
        let grid = grid::run(&ctx, &cell, settings(60, degree)).expect("grid");
        let ones = vec![1.0; grid.len()];
        let mut errors = vec![(grid.integrate(&ones) / volume - 1.0).abs()];
        for &(_, centre, alpha) in &cases {
            let value = integrate(&grid, |r| periodic_gaussian(SKEW, centre, alpha, r));
            errors.push((value / exact(alpha) - 1.0).abs());
        }
        println!(
            "degree {degree}: {:6} of {:6} points, reach {:.2} Bohr: volume {:.1e}, {}",
            grid.len(),
            grid.visited,
            grid.reach,
            errors[0],
            cases
                .iter()
                .zip(&errors[1..])
                .map(|(c, e)| format!("{} {e:.1e}", c.0))
                .collect::<Vec<_>>()
                .join(", ")
        );
        assert!(grid.reach < grid.support);
        assert!(grid.weights.iter().all(|w| *w > 0.0 && w.is_finite()));
        table.push(errors);
    }
    for (level, bound) in [(0, 2e-3), (1, 1e-3), (2, 2e-4)] {
        for (index, error) in table[level].iter().enumerate() {
            assert!(*error < bound, "level {level}, case {index}: {error:e}");
        }
    }
    // A compact function on an atom is integrated far better than the rest.
    assert!(table[0][1] < 5e-6 && table[1][1] < 5e-7 && table[2][1] < 5e-7);
    // The volume and the diffuse function improve with every level.
    for case in [0, 2] {
        assert!(table[1][case] < 0.5 * table[0][case], "case {case}");
        assert!(table[2][case] < 0.5 * table[1][case], "case {case}");
    }
}

/// Two species of very different size on an fcc lattice: no size adjustment
/// is applied, and none is needed for the volume or for functions on either.
#[test]
fn rock_salt_integrates_on_both_species() {
    let ctx = Ctx::new();
    let (vectors, atoms) = lih(7.716);
    let crystal = crystal(vectors, &atoms);
    let cell = Cell::from_basis_sets(
        &ctx,
        &crystal,
        0,
        lih_compact_basis(&atoms),
        compact_auxiliary(&atoms),
    )
    .expect("cell");
    let grid = grid::run(&ctx, &cell, GridSettings::medium()).expect("grid");
    let ones = vec![1.0; grid.len()];
    let volume = (grid.integrate(&ones) / cell.volume() - 1.0).abs();
    let on_li = integrate(&grid, |r| periodic_gaussian(vectors, atoms[0].1, 2.0, r));
    let on_h = integrate(&grid, |r| periodic_gaussian(vectors, atoms[1].1, 0.6, r));
    let exact = |alpha: f64| (PI / alpha).powf(1.5);
    println!(
        "LiH medium, {} points: volume {volume:.1e}, on Li {:.1e}, on H {:.1e}",
        grid.len(),
        (on_li / exact(2.0) - 1.0).abs(),
        (on_h / exact(0.6) - 1.0).abs()
    );
    assert!(volume < 1e-3);
    assert!((on_li / exact(2.0) - 1.0).abs() < 1e-5);
    assert!((on_h / exact(0.6) - 1.0).abs() < 1e-5);
}

/// The replicated grid is the primitive one in every cell of the supercell,
/// and integrates a function of the supercell's period.
#[test]
fn a_replicated_grid_is_the_primitive_grid_in_every_cell() {
    let ctx = Ctx::new();
    let atoms = h2_he();
    let crystal = crystal(SKEW, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let grid = grid::run(&ctx, &cell, settings(30, 15)).expect("grid");
    let n = [2, 1, 3];
    let big = grid.replicated(SKEW, n);
    assert_eq!(big.len(), 6 * grid.len());
    assert_eq!(big.atoms, 18);
    let (vectors, all) = replicate(SKEW, &atoms, n);
    for (point, &owner) in big.points.iter().zip(&big.owners).step_by(97) {
        let d = [0, 1, 2].map(|c| point[c] - all[owner].1[c]);
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(
            r <= grid.reach * (1.0 + 1e-12),
            "a point is not about its owner"
        );
    }
    // A Gaussian with the period of the supercell, not of the primitive
    // cell: on the helium atom of one cell only.
    let centre = all[atoms.len() + 2].1;
    let value = integrate(&big, |r| periodic_gaussian(vectors, centre, 1.5, r));
    let exact = (PI / 1.5_f64).powf(1.5);
    println!(
        "replicated: relative error {:.1e}",
        (value / exact - 1.0).abs()
    );
    assert!(
        (value / exact - 1.0).abs() < 1e-3,
        "{value} against {exact}"
    );
    let ones = vec![1.0; big.len()];
    assert!((big.integrate(&ones) / (6.0 * cell.volume()) - 1.0).abs() < 5e-3);
}

/// One, two and eight threads give the same grid, bit for bit.
#[test]
fn the_grid_is_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let build = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| grid::run(&ctx, &cell, settings(24, 11)).expect("grid"))
    };
    let one = build(1);
    for threads in [2, 8] {
        let many = build(threads);
        assert_eq!(one.owners, many.owners);
        let same = one
            .weights
            .iter()
            .zip(&many.weights)
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && one
                .points
                .iter()
                .flatten()
                .zip(many.points.iter().flatten())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "{threads} threads changed the grid");
    }
}

/// What the quadrature does not do, it says before building anything.
#[test]
fn unsupported_grids_are_refused_by_name() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let code = |settings| {
        let error = grid::run(&ctx, &cell, settings).expect_err("a refusal");
        (error.code().to_string(), error.to_string())
    };
    let (kind, _) = code(settings(0, 11));
    assert_eq!(kind, "INVALID_INPUT");
    let (kind, message) = code(GridSettings {
        radial: 4000,
        angular_degree: 131,
        prune: false,
    });
    assert_eq!(kind, "UNSUPPORTED");
    assert!(
        message.contains("exceed the ceiling of 8000000"),
        "{message}"
    );

    // Iron: inside the reviewed radial scales and radii since they reached
    // krypton (2026-10-20), so its grid builds. No crystal can name an
    // element past krypton, so the refusal itself is held by the molecular
    // grid's unit test, whose constant this grid reads.
    let heavy = [(26, [0.5, 0.5, 0.5])];
    let other = common::crystal(SKEW, &heavy);
    let cell = Cell::from_basis_sets(
        &ctx,
        &other,
        0,
        compact_auxiliary(&heavy),
        compact_auxiliary(&heavy),
    )
    .expect("cell");
    let iron = grid::run(&ctx, &cell, settings(20, 9)).expect("iron's grid");
    assert!(!iron.weights.is_empty());
    drop(iron);

    let cancelled = Ctx::new();
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    cancelled.cancel_token().cancel();
    let error = grid::run(&cancelled, &cell, settings(20, 9)).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");

    // The points of a fine grid are above the megabyte the budget counts from.
    let small = Ctx::new().with_memory_limit(1 << 20);
    let error = grid::run(&small, &cell, GridSettings::fine()).expect_err("memory");
    assert_eq!(error.code(), "MEM_EXCEEDED");
}
