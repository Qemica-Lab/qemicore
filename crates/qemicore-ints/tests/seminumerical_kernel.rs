//! The batched point-potential kernel against the references it has to equal.
//!
//! The independent references are the electrostatic-potential routine
//! (`esp::electron_potential`, one density-contracted number per point), the
//! engine's nuclear-attraction matrix, and the far-field monopole limit, which
//! shares nothing with the kernel at all.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_ints::seminumerical_k::{self, BATCH, PairScreening, PointPotential};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, esp};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

/// Three centres carrying `s`, `p`, Cartesian and pure `d`, and Cartesian and
/// pure `f` shells, contracted and not: every transform and every angular
/// momentum the seminumerical exchange will meet in a production basis.
fn high_l_basis() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("C", Point::bohr(1.9, 0.6, -0.4)).expect("C"),
            Atom::new("H", Point::bohr(-0.7, 1.5, 0.9)).expect("H"),
        ],
        0,
        2,
    )
    .expect("molecule");
    let c = |k: usize| mol.atoms[k].position;
    let shells = vec![
        Shell::new(0, vec![11.0, 1.9, 0.4], &[0.3, 0.5, 0.4], c(0), 0).expect("s"),
        Shell::new(1, vec![2.3, 0.6], &[0.6, 0.5], c(0), 0).expect("p"),
        Shell::new(2, vec![1.1], &[1.0], c(0), 0).expect("cartesian d"),
        Shell::new_pure(3, vec![0.9], &[1.0], c(0), 0).expect("pure f"),
        Shell::new(0, vec![0.7], &[1.0], c(1), 1).expect("s"),
        Shell::new_pure(2, vec![1.7, 0.5], &[0.6, 0.5], c(1), 1).expect("pure d"),
        Shell::new(3, vec![0.8], &[1.0], c(1), 1).expect("cartesian f"),
        Shell::new(1, vec![0.9, 0.3], &[0.7, 0.4], c(2), 2).expect("p"),
    ];
    (
        mol,
        BasisSet {
            shells,
            name: "s p d f, both conventions".into(),
        },
    )
}

/// Deterministic points scattered through and around the molecule, some of
/// them on a nucleus and on a product centre, where the Boys argument is zero.
fn probe_points(count: usize) -> Vec<[f64; 3]> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 8.0 - 4.0
    };
    let mut points = vec![[0.0, 0.0, 0.0], [1.9, 0.6, -0.4], [0.95, 0.3, -0.2]];
    while points.len() < count {
        points.push([next(), next(), next()]);
    }
    points.truncate(count);
    points
}

fn table(points: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..points * n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
        .collect()
}

/// The full `A(r_g)` matrix at every point, assembled from the shell-pair
/// blocks. Test scaffolding: the production routes never hold it.
fn full_matrices(kernel: &PointPotential, basis: &BasisSet, points: &[[f64; 3]]) -> Vec<f64> {
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let offsets = basis.shell_offsets();
    let mut out = vec![0.0; points.len() * n * n];
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            let blocks = kernel.blocks(&ctx, i, j, points).expect("blocks");
            let (ni, nj) = (si.size(), sj.size());
            for q in 0..points.len() {
                for a in 0..ni {
                    for b in 0..nj {
                        out[(q * n + offsets[i] + a) * n + offsets[j] + b] =
                            blocks[(q * ni + a) * nj + b];
                    }
                }
            }
        }
    }
    out
}

/// **Every element of every block equals the electrostatic-potential routine's
/// value for the density that selects it**, to 1e-12, through `f` shells in
/// both conventions.
///
/// `electron_potential` returns `Σ P_μν A_μν`; the symmetric unit density
/// `(e_a e_bᵀ + e_b e_aᵀ)/2` makes that `A_ab` itself.
#[test]
fn blocks_match_the_electrostatic_potential_element_by_element() {
    let (_, basis) = high_l_basis();
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let points = probe_points(9);
    let kernel = PointPotential::new(&ctx, &basis, PairScreening::Unscreened).expect("kernel");
    let ours = full_matrices(&kernel, &basis, &points);

    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for a in 0..n {
        for b in 0..=a {
            let mut density = Matrix::zeros(n, n);
            density.set(a, b, 0.5);
            density.set(b, a, if a == b { 1.0 } else { 0.5 });
            let reference =
                esp::electron_potential(&ctx, &basis, &density, &points).expect("potential");
            for (q, want) in reference.iter().enumerate() {
                let got = ours[(q * n + a) * n + b];
                let mirrored = ours[(q * n + b) * n + a];
                worst = worst.max((got - want).abs()).max((mirrored - want).abs());
                largest = largest.max(want.abs());
            }
        }
    }
    println!(
        "point-potential blocks vs esp: max |Δ| = {worst:.3e} over {n}² elements × 9 points, largest element {largest:.3}"
    );
    assert!(largest > 0.5, "trivial fixture");
    assert!(worst < 1e-12, "blocks differ from esp by {worst:.3e}");
}

/// **The contracted form is the matrix times the vector**, across a batch
/// boundary and for several tables at once, and the one-call entry point is
/// the prepared one bit for bit.
#[test]
fn the_contraction_is_the_matrix_applied_to_each_table() {
    let (_, basis) = high_l_basis();
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let points = probe_points(BATCH + 7);
    let kernel = PointPotential::new(&ctx, &basis, PairScreening::Unscreened).expect("kernel");
    let full = full_matrices(&kernel, &basis, &points);
    let (f0, f1) = (table(points.len(), n, 3), table(points.len(), n, 11));

    let got = kernel
        .contract(&ctx, &points, &[&f0, &f1])
        .expect("contract");
    assert_eq!(got.tables(), 2);
    assert_eq!(got.points(), points.len());
    assert_eq!(got.stats.skipped, 0);
    assert!(got.neglected.iter().all(|&v| v == 0.0));
    let mut worst = 0.0_f64;
    for (t, f) in [&f0, &f1].into_iter().enumerate() {
        for q in 0..points.len() {
            let row = got.row(q, t);
            for a in 0..n {
                let want: f64 = (0..n)
                    .map(|b| full[(q * n + a) * n + b] * f[q * n + b])
                    .sum();
                worst = worst.max((row[a] - want).abs());
            }
        }
    }
    assert!(worst < 1e-12, "contraction differs by {worst:.3e}");

    let one_call = seminumerical_k::run(
        &ctx,
        &basis,
        &points,
        &[&f0, &f1],
        PairScreening::Unscreened,
    )
    .expect("run");
    for q in 0..points.len() {
        for t in 0..2 {
            assert_eq!(
                one_call
                    .row(q, t)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                got.row(q, t)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// **The weighted sum with `−Z` at the nuclei is the nuclear-attraction
/// matrix**, to 1e-12 — the engine's own one-electron path, which the SCF's
/// core Hamiltonian is built from.
#[test]
fn the_weighted_sum_over_the_nuclei_is_the_nuclear_attraction_matrix() {
    let (mol, basis) = high_l_basis();
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let reference = MdEngine::new()
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .expect("nuclear attraction");
    let points: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let weights: Vec<f64> = mol.atoms.iter().map(|a| -f64::from(a.z)).collect();
    let kernel = PointPotential::new(&ctx, &basis, PairScreening::Unscreened).expect("kernel");
    let got = kernel.weighted(&ctx, &points, &weights).expect("weighted");
    let mut worst = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            worst = worst.max((got.matrix.get(a, b) - reference.get(a, b)).abs());
        }
    }
    assert!(
        got.matrix.is_symmetric(1e-13),
        "the weighted sum is symmetric"
    );
    assert!(got.neglected <= 0.0);
    assert!(worst < 1e-12, "weighted sum differs from V by {worst:.3e}");
}

/// **Far away a charge distribution is its charge**: `A_μν(R) → S_μν / R`,
/// with the residual falling as the dipole's `1/R²`. No Boys function, no
/// Hermite table and no shared code in the reference.
#[test]
fn far_away_the_potential_matrix_is_the_overlap_over_the_distance() {
    let (mol, basis) = high_l_basis();
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let overlap = MdEngine::new()
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let kernel = PointPotential::new(&ctx, &basis, PairScreening::Unscreened).expect("kernel");
    let mut residuals = Vec::new();
    for r in [500.0_f64, 2000.0] {
        let point = [r / 3.0_f64.sqrt(); 3];
        let got = kernel.weighted(&ctx, &[point], &[1.0]).expect("weighted");
        let mut worst = 0.0_f64;
        for a in 0..n {
            for b in 0..n {
                worst = worst.max((got.matrix.get(a, b) - overlap.get(a, b) / r).abs() * r);
            }
        }
        residuals.push(worst);
    }
    let ratio = residuals[0] / residuals[1];
    assert!(
        (3.5..4.5).contains(&ratio),
        "R·|A − S/R| is {:.3e} at R and {:.3e} at 4R: ratio {ratio:.3}, a dipole tail demands 4",
        residuals[0],
        residuals[1]
    );
}

/// **The bound is a bound**: at every probe point, for every shell pair, it is
/// at least the largest element of the block, and the pair supremum is at
/// least the bound. The looseness is printed, not hidden.
#[test]
fn the_shell_pair_bound_majorises_every_element() {
    let (_, basis) = high_l_basis();
    let ctx = Ctx::new();
    let points = probe_points(40);
    let kernel = PointPotential::new(&ctx, &basis, PairScreening::default()).expect("kernel");
    let ns = basis.shells.len();
    let (mut tightest, mut loosest) = (f64::INFINITY, 0.0_f64);
    for i in 0..ns {
        for j in 0..=i {
            let blocks = kernel.blocks(&ctx, i, j, &points).expect("blocks");
            let stride = basis.shells[i].size() * basis.shells[j].size();
            let supremum = kernel.pair_supremum(i, j).expect("supremum");
            for (q, point) in points.iter().enumerate() {
                let actual = blocks[q * stride..(q + 1) * stride]
                    .iter()
                    .fold(0.0_f64, |m, v| m.max(v.abs()));
                let bound = kernel.bound(i, j, *point).expect("bound");
                assert!(
                    bound >= actual,
                    "pair ({i},{j}) point {q}: bound {bound:.6e} below the element {actual:.6e}"
                );
                assert!(supremum >= bound, "supremum below a point bound");
                if actual > 1e-6 {
                    tightest = tightest.min(bound / actual);
                    loosest = loosest.max(bound / actual);
                }
            }
        }
    }
    assert_eq!(
        kernel.bound(0, 1, points[5]).expect("bound").to_bits(),
        kernel.bound(1, 0, points[5]).expect("bound").to_bits(),
        "the bound does not depend on the order the pair is named in"
    );
    println!(
        "point-potential bound / largest element: {tightest:.2} (tightest) to {loosest:.1} (loosest) over elements above 1e-6"
    );
    assert!(tightest >= 1.0);
}

/// A chain of well-separated centres: the system where shell pairs carry no
/// overlap and the screening has something to skip.
fn separated_chain(centres: usize) -> BasisSet {
    let shells = (0..centres)
        .flat_map(|k| {
            let c = Point::bohr(7.0 * k as f64, 0.3 * k as f64, 0.0);
            [
                Shell::new(0, vec![3.4, 0.6], &[0.4, 0.7], c, k).expect("s"),
                Shell::new(1, vec![1.1], &[1.0], c, k).expect("p"),
                Shell::new_pure(2, vec![0.9], &[1.0], c, k).expect("d"),
            ]
        })
        .collect();
    BasisSet {
        shells,
        name: "separated chain".into(),
    }
}

/// **What the screening leaves out is within the bound it reports**, point by
/// point, for the contraction and for the weighted sum; it does skip, and a
/// tighter threshold skips less and leaves less out.
#[test]
fn the_screened_results_are_within_the_reported_neglected_bound() {
    let basis = separated_chain(4);
    let ctx = Ctx::new();
    let n = basis.n_functions();
    let points: Vec<[f64; 3]> = probe_points(60)
        .into_iter()
        .enumerate()
        .map(|(k, p)| [p[0] + 7.0 * (k % 4) as f64, p[1], p[2]])
        .collect();
    let f = table(points.len(), n, 5);
    let weights: Vec<f64> = table(points.len(), 1, 8);
    let exact = PointPotential::new(&ctx, &basis, PairScreening::Unscreened).expect("kernel");
    let g_exact = exact.contract(&ctx, &points, &[&f]).expect("contract");
    let v_exact = exact.weighted(&ctx, &points, &weights).expect("weighted");

    let mut previous_skipped = u64::MAX;
    for threshold in [1e-4, 1e-7, 1e-10] {
        let kernel = PointPotential::new(&ctx, &basis, PairScreening::Rigorous { threshold })
            .expect("kernel");
        let g = kernel.contract(&ctx, &points, &[&f]).expect("contract");
        let mut worst_ratio = 0.0_f64;
        let mut worst_error = 0.0_f64;
        for q in 0..points.len() {
            let error = g
                .row(q, 0)
                .iter()
                .zip(g_exact.row(q, 0))
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                error <= g.neglected[q] + 1e-15,
                "threshold {threshold:e}, point {q}: error {error:.3e} above the bound {:.3e}",
                g.neglected[q]
            );
            worst_error = worst_error.max(error);
            if error > 0.0 {
                worst_ratio = worst_ratio.max(g.neglected[q] / error);
            }
        }
        let total = g.stats.evaluated + g.stats.skipped;
        assert_eq!(
            total,
            (points.len() * exact.shells() * (exact.shells() + 1) / 2) as u64
        );
        assert!(g.stats.skipped > 0, "nothing skipped at {threshold:e}");
        assert!(
            g.stats.skipped <= previous_skipped,
            "a tighter threshold skipped more"
        );
        previous_skipped = g.stats.skipped;

        let v = kernel.weighted(&ctx, &points, &weights).expect("weighted");
        let v_error = v
            .matrix
            .axpy(-1.0, &v_exact.matrix)
            .expect("axpy")
            .max_abs();
        assert!(
            v_error <= v.neglected + 1e-15,
            "weighted sum at {threshold:e}: error {v_error:.3e} above the bound {:.3e}",
            v.neglected
        );
        println!(
            "point-potential screening {threshold:e}: skipped {}/{total} pair-points, max error {worst_error:.2e}, largest bound/error {worst_ratio:.1}; weighted error {v_error:.2e} ≤ bound {:.2e}",
            g.stats.skipped, v.neglected
        );
    }
}

/// **Bitwise the same on one, two and eight threads**, screened and not, for
/// both contracted forms.
#[test]
fn the_results_do_not_depend_on_the_thread_count() {
    let basis = separated_chain(2);
    let n = basis.n_functions();
    let points = probe_points(3 * BATCH + 17);
    let f = table(points.len(), n, 2);
    let weights = table(points.len(), 1, 4);
    for screening in [
        PairScreening::Unscreened,
        PairScreening::Rigorous { threshold: 1e-8 },
    ] {
        let build = || {
            let ctx = Ctx::new();
            let kernel = PointPotential::new(&ctx, &basis, screening).expect("kernel");
            let g = kernel.contract(&ctx, &points, &[&f]).expect("contract");
            let v = kernel.weighted(&ctx, &points, &weights).expect("weighted");
            let mut bits: Vec<u64> = (0..points.len())
                .flat_map(|q| g.row(q, 0).iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                .collect();
            bits.extend(g.neglected.iter().map(|v| v.to_bits()));
            bits.extend(v.matrix.as_slice().iter().map(|v| v.to_bits()));
            bits.push(v.neglected.to_bits());
            bits.push(g.stats.skipped);
            bits
        };
        let reference = build();
        for threads in [1, 2, 8] {
            let bits = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(build);
            assert_eq!(bits, reference, "{threads} threads changed the bits");
        }
    }
}

/// Malformed input, the memory ceiling and cancellation are refused by name.
#[test]
fn refusals() {
    let basis = separated_chain(2);
    let ctx = Ctx::new();
    let n = basis.n_functions();
    for threshold in [0.0, -1e-9, f64::NAN, f64::INFINITY] {
        let err = PointPotential::new(&ctx, &basis, PairScreening::Rigorous { threshold })
            .expect_err("threshold");
        assert_eq!(err.code(), "INVALID_INPUT", "threshold {threshold}");
    }
    let empty = BasisSet {
        shells: Vec::new(),
        name: "empty".into(),
    };
    assert_eq!(
        PointPotential::new(&ctx, &empty, PairScreening::Unscreened)
            .expect_err("empty basis")
            .code(),
        "INVALID_INPUT"
    );
    let too_high = BasisSet {
        shells: vec![Shell::new(7, vec![1.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).expect("k")],
        name: "l = 7".into(),
    };
    assert_eq!(
        PointPotential::new(&ctx, &too_high, PairScreening::Unscreened)
            .expect_err("l = 7")
            .code(),
        "UNSUPPORTED"
    );

    let kernel = PointPotential::new(&ctx, &basis, PairScreening::Unscreened).expect("kernel");
    let points = probe_points(5);
    let f = table(points.len(), n, 1);
    assert_eq!(
        kernel
            .contract(&ctx, &[], &[&[]])
            .expect_err("no points")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        kernel
            .contract(&ctx, &points, &[])
            .expect_err("no tables")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        kernel
            .contract(&ctx, &points, &[&f[1..]])
            .expect_err("short table")
            .code(),
        "INVALID_INPUT"
    );
    let mut poisoned = f.clone();
    poisoned[3] = f64::NAN;
    assert_eq!(
        kernel
            .contract(&ctx, &points, &[&poisoned])
            .expect_err("NaN table")
            .code(),
        "INVALID_INPUT"
    );
    let mut bad_points = points.clone();
    bad_points[2][1] = f64::INFINITY;
    assert_eq!(
        kernel
            .contract(&ctx, &bad_points, &[&f])
            .expect_err("infinite point")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        kernel
            .weighted(&ctx, &[], &[])
            .expect_err("no points")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        kernel
            .weighted(&ctx, &points, &[1.0])
            .expect_err("weight count")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        kernel.bound(9, 0, points[0]).expect_err("shell").code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        kernel
            .blocks(&ctx, 0, 9, &points)
            .expect_err("shell")
            .code(),
        "INVALID_INPUT"
    );
}

/// The workspace is admitted, not assumed — a grid whose rows exceed the
/// budget is refused before anything is allocated — and a cancelled context
/// is refused at every entry.
#[test]
fn the_memory_ceiling_and_cancellation_are_refused() {
    let basis = separated_chain(2);
    let n = basis.n_functions();
    let kernel =
        PointPotential::new(&Ctx::new(), &basis, PairScreening::Unscreened).expect("kernel");
    let points = probe_points(5);
    let f = table(points.len(), n, 1);
    let many = probe_points(40_000);
    let big = vec![0.0; many.len() * n];
    let quote = kernel
        .contract_workspace_bytes(many.len(), 1)
        .expect("quote");
    assert!(quote > 1 << 20);
    let tight = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        kernel
            .contract(&tight, &many, &[&big])
            .expect_err("memory")
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tight.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        kernel
            .contract(&cancelled, &points, &[&f])
            .expect_err("cancelled")
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        kernel
            .weighted(&cancelled, &points, &[1.0; 5])
            .expect_err("cancelled")
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        PointPotential::new(&cancelled, &basis, PairScreening::Unscreened)
            .expect_err("cancelled")
            .code(),
        "CANCELLED"
    );
}
