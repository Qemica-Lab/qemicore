//! The direct solver against the dense one, on sectors of at most a few
//! hundred determinants.

use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use super::super::{
    Reference, Sector, Solver, build, determinants, dimension, lowest_of_spin, lowest_of_spin_with,
    lowest_with, one_particle_density, one_particle_density_with, roots, roots_with, run,
    solve_with,
};
use super::*;
use crate::active::ActiveHamiltonian;
use crate::casscf::{two_particle_density, two_particle_density_with};

/// Deterministic pseudo-random numbers in `(−1, 1)`.
fn stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// A random Hamiltonian with the real symmetries `casci` requires.
fn random_hamiltonian(m: usize, seed: u64) -> ActiveHamiltonian {
    let mut next = stream(seed);
    let mut one_body = Matrix::square(m);
    for p in 0..m {
        for q in 0..=p {
            let value = next();
            one_body.set(p, q, value);
            one_body.set(q, p, value);
        }
    }
    let mut two_body = vec![0.0; m.pow(4)];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    for p in 0..m {
        for q in 0..=p {
            for r in 0..m {
                for s in 0..=r {
                    if (p, q) < (r, s) {
                        continue;
                    }
                    let value = 0.3 * next();
                    for (a, b, c, e) in [
                        (p, q, r, s),
                        (q, p, r, s),
                        (p, q, s, r),
                        (q, p, s, r),
                        (r, s, p, q),
                        (s, r, p, q),
                        (r, s, q, p),
                        (s, r, q, p),
                    ] {
                        two_body[at(a, b, c, e)] = value;
                    }
                }
            }
        }
    }
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: -1.25,
    }
}

/// Two copies of a two-orbital fragment that do not interact: many levels
/// are degenerate and mix spins in whatever basis a solver returns.
fn two_fragments() -> ActiveHamiltonian {
    let m = 4;
    let mut one = Matrix::zeros(m, m);
    let mut two = vec![0.0; m.pow(4)];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    for base in [0, 2] {
        one.set(base, base, -1.1);
        one.set(base + 1, base + 1, -0.4);
        one.set(base, base + 1, 0.15);
        one.set(base + 1, base, 0.15);
        for (p, q, r, s, v) in [
            (0, 0, 0, 0, 0.65),
            (1, 1, 1, 1, 0.68),
            (0, 0, 1, 1, 0.64),
            (0, 1, 0, 1, 0.18),
            (0, 0, 0, 1, 0.05),
            (0, 1, 1, 1, -0.03),
        ] {
            let (p, q, r, s) = (p + base, q + base, r + base, s + base);
            for (a, b, c, d) in [
                (p, q, r, s),
                (q, p, r, s),
                (p, q, s, r),
                (q, p, s, r),
                (r, s, p, q),
                (s, r, p, q),
                (r, s, q, p),
                (s, r, q, p),
            ] {
                two[at(a, b, c, d)] = v;
            }
        }
    }
    ActiveHamiltonian {
        one_body: one,
        two_body: two,
        core_energy: -2.5,
    }
}

fn overlap(a: &Reference, b: &Reference) -> f64 {
    a.coefficients
        .iter()
        .zip(&b.coefficients)
        .map(|(x, y)| x * y)
        .sum()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}

/// The sectors every comparison runs over: closed shell, open shell with
/// either spin in the majority, one spin empty, and a few hundred
/// determinants.
const CASES: [(usize, Sector, u64); 7] = [
    (4, Sector { alpha: 2, beta: 2 }, 7),
    (4, Sector { alpha: 3, beta: 1 }, 11),
    (5, Sector { alpha: 2, beta: 1 }, 13),
    (5, Sector { alpha: 1, beta: 3 }, 17),
    (5, Sector { alpha: 3, beta: 0 }, 19),
    (6, Sector { alpha: 3, beta: 3 }, 23),
    (6, Sector { alpha: 4, beta: 2 }, 29),
];

#[test]
fn the_product_is_the_dense_matrix_times_the_vector() {
    let ctx = Ctx::new();
    let mut worst = 0.0_f64;
    for (m, sector, seed) in CASES {
        let h = random_hamiltonian(m, seed);
        let d = dimension(m, sector).unwrap();
        let states = determinants(m, sector, d);
        let matrix = build(&ctx, &h.one_body, &h.two_body, &states).unwrap();
        let mut next = stream(seed + 100);
        let vector: Vec<f64> = (0..d).map(|_| next()).collect();
        let product = hamiltonian_product(&ctx, &h, sector, &vector).unwrap();
        for (row, &found) in product.iter().enumerate() {
            let mut expected = 0.0;
            for (col, &c) in vector.iter().enumerate() {
                expected += matrix.get(row, col) * c;
            }
            worst = worst.max((found - expected).abs());
        }
    }
    assert!(worst < 1e-12, "{worst:e}");
    let h = random_hamiltonian(3, 5);
    let short = hamiltonian_product(&ctx, &h, Sector { alpha: 1, beta: 1 }, &[1.0; 4]);
    assert_eq!(short.unwrap_err().code(), "INVALID_INPUT");
}

#[test]
fn the_lowest_state_and_its_densities_agree_with_the_dense_solver() {
    let ctx = Ctx::new();
    for (m, sector, seed) in CASES {
        let h = random_hamiltonian(m, seed);
        let dense = run(&ctx, &h, sector).unwrap();
        let direct = lowest_with(&ctx, &h, sector, Solver::Direct).unwrap();
        assert!((direct.energy - dense.energy).abs() < 1e-10, "{sector:?}");
        assert!((direct.active_energy - dense.active_energy).abs() < 1e-10);
        assert_eq!(direct.determinants, dense.determinants);
        assert!(direct.residual_norm < 10.0 * RESIDUAL_TOLERANCE);
        assert!(direct.norm_error < 1e-12);
        let sign = overlap(&direct, &dense).signum();
        let flipped: Vec<f64> = direct.coefficients.iter().map(|c| sign * c).collect();
        assert!(largest_difference(&flipped, &dense.coefficients) < 1e-8);

        // Each contraction against the dense one on the same vector, to
        // rounding, and across the two solvers' vectors.
        let ladder = one_particle_density(&ctx, m, sector, &dense).unwrap();
        let table = one_particle_density_with(&ctx, m, sector, &dense, Solver::Direct).unwrap();
        assert!(largest_difference(ladder.alpha.as_slice(), table.alpha.as_slice()) < 1e-13);
        assert!(largest_difference(ladder.beta.as_slice(), table.beta.as_slice()) < 1e-13);
        let own = one_particle_density_with(&ctx, m, sector, &direct, Solver::Direct).unwrap();
        assert!(largest_difference(ladder.alpha.as_slice(), own.alpha.as_slice()) < 1e-8);
        assert!(largest_difference(ladder.beta.as_slice(), own.beta.as_slice()) < 1e-8);

        let ladder = two_particle_density(&ctx, m, sector, &dense).unwrap();
        let table = two_particle_density_with(&ctx, m, sector, &dense, Solver::Direct).unwrap();
        assert!(largest_difference(&ladder, &table) < 1e-13);
        let own = two_particle_density_with(&ctx, m, sector, &direct, Solver::Direct).unwrap();
        assert!(largest_difference(&ladder, &own) < 1e-8);

        let expected =
            crate::sci::spin_squared(&ctx, m, &dense.determinants, &dense.coefficients).unwrap();
        let table = super::super::spin_squared(&ctx, m, sector, &dense, Solver::Direct).unwrap();
        assert!((table - expected).abs() < 1e-12, "{table} {expected}");
        let own = super::super::spin_squared(&ctx, m, sector, &direct, Solver::Direct).unwrap();
        assert!((own - expected).abs() < 1e-8);
    }
}

#[test]
fn several_roots_agree_with_the_dense_solver() {
    let ctx = Ctx::new();
    for (m, sector, seed) in CASES {
        let h = random_hamiltonian(m, seed);
        let d = dimension(m, sector).unwrap();
        let count = 5.min(d);
        let dense = roots(&ctx, &h, sector, count).unwrap();
        let direct = roots_with(&ctx, &h, sector, count, Solver::Direct).unwrap();
        assert_eq!(direct.len(), count);
        for (k, (a, b)) in direct.iter().zip(&dense).enumerate() {
            assert!((a.energy - b.energy).abs() < 1e-10, "{sector:?} root {k}");
            assert!(a.residual_norm < 10.0 * RESIDUAL_TOLERANCE);
            // A random Hamiltonian has no degenerate roots: the vectors
            // agree up to sign.
            assert!((overlap(a, b).abs() - 1.0).abs() < 1e-12, "{sector:?} {k}");
            for other in &direct[..k] {
                assert!(overlap(a, other).abs() < 1e-10);
            }
        }
        // The whole spectrum of a small sector, the subspace complete.
        if d <= 20 {
            let dense = roots(&ctx, &h, sector, d).unwrap();
            let direct = roots_with(&ctx, &h, sector, d, Solver::Direct).unwrap();
            for (a, b) in direct.iter().zip(&dense) {
                assert!((a.energy - b.energy).abs() < 1e-10);
            }
        }
        assert!(roots_with(&ctx, &h, sector, 0, Solver::Direct).is_err());
        assert!(roots_with(&ctx, &h, sector, d + 1, Solver::Direct).is_err());
    }
}

#[test]
fn degenerate_roots_span_the_dense_solvers_eigenspaces() {
    let ctx = Ctx::new();
    let h = two_fragments();
    let sector = Sector { alpha: 2, beta: 2 };
    let d = dimension(4, sector).unwrap();
    let all = roots(&ctx, &h, sector, d).unwrap();
    // A count that ends on a level boundary, past several degenerate levels.
    let count = (6..d)
        .find(|&k| all[k].energy - all[k - 1].energy > 1e-6)
        .unwrap();
    assert!(
        all[..count]
            .windows(2)
            .any(|pair| pair[1].energy - pair[0].energy < 1e-9),
        "the fragments must have a degenerate level below the cut"
    );
    let direct = roots_with(&ctx, &h, sector, count, Solver::Direct).unwrap();
    for (a, b) in direct.iter().zip(&all) {
        assert!((a.energy - b.energy).abs() < 1e-10);
        assert!(a.residual_norm < 10.0 * RESIDUAL_TOLERANCE);
    }
    // Each direct root lies in the span of the dense roots of its energy,
    // and the direct roots are orthonormal.
    for (k, a) in direct.iter().enumerate() {
        let weight: f64 = all
            .iter()
            .filter(|b| (b.energy - a.energy).abs() < 1e-8)
            .map(|b| overlap(a, b).powi(2))
            .sum();
        assert!((weight - 1.0).abs() < 1e-9, "root {k}: {weight}");
        for other in &direct[..k] {
            assert!(overlap(a, other).abs() < 1e-10);
        }
    }
}

#[test]
fn spin_roots_are_the_dense_solvers_and_a_cut_level_is_refused() {
    let ctx = Ctx::new();
    // Random Hamiltonians: singlets among triplets, doublets among quartets.
    for (m, sector, seed) in CASES {
        let h = random_hamiltonian(m, seed);
        let spin = 0.5 * sector.alpha.abs_diff(sector.beta) as f64;
        for count in [1, 2, 3] {
            let dense = lowest_of_spin(&ctx, &h, sector, count);
            let direct = lowest_of_spin_with(&ctx, &h, sector, count, Solver::Direct);
            match (dense, direct) {
                (Ok(dense), Ok(direct)) => {
                    assert_eq!(direct.len(), count);
                    for (a, b) in direct.iter().zip(&dense) {
                        assert!((a.reference.energy - b.reference.energy).abs() < 1e-10);
                        assert!((a.spin_squared - spin * (spin + 1.0)).abs() < 1e-8);
                        assert!((a.spin_squared - b.spin_squared).abs() < 1e-8);
                        assert!((overlap(&a.reference, &b.reference).abs() - 1.0).abs() < 1e-10);
                        assert!(a.reference.residual_norm < 1e-8);
                    }
                }
                (Err(dense), Err(direct)) => assert_eq!(dense.code(), direct.code()),
                (dense, direct) => panic!(
                    "{sector:?} {count}: dense {:?}, direct {:?}",
                    dense.map(|_| ()),
                    direct.map(|_| ())
                ),
            }
        }
        // One state of a spin is the root `solve_with` names.
        let named = solve_with(
            &ctx,
            &h,
            sector,
            super::super::Root::OfSpin { index: 1, count: 2 },
            Solver::Direct,
        );
        let listed = lowest_of_spin(&ctx, &h, sector, 2);
        if let (Ok(named), Ok(listed)) = (named, listed) {
            assert!((named.energy - listed[1].reference.energy).abs() < 1e-10);
        }
    }
    // Degenerate, spin-mixed levels: every count agrees with the dense
    // solver on what is returned and on what is refused.
    let h = two_fragments();
    for sector in [Sector { alpha: 2, beta: 2 }, Sector { alpha: 3, beta: 1 }] {
        let spin = 0.5 * (sector.alpha - sector.beta) as f64;
        let available = if sector.beta == 2 { 20 } else { 15 };
        let mut refused = 0;
        for count in 1..=available + 1 {
            let dense = lowest_of_spin(&ctx, &h, sector, count);
            let direct = lowest_of_spin_with(&ctx, &h, sector, count, Solver::Direct);
            match (dense, direct) {
                (Ok(dense), Ok(direct)) => {
                    assert_eq!(direct.len(), count);
                    for (a, b) in direct.iter().zip(&dense) {
                        assert!((a.reference.energy - b.reference.energy).abs() < 1e-9);
                        assert!((a.spin_squared - spin * (spin + 1.0)).abs() < 1e-8);
                    }
                }
                (Err(dense), Err(direct)) => {
                    assert_eq!(dense.code(), direct.code(), "{sector:?} {count}");
                    refused += 1;
                }
                (dense, direct) => panic!(
                    "{sector:?} {count}: dense {:?}, direct {:?}",
                    dense.map(|_| ()),
                    direct.map(|_| ())
                ),
            }
        }
        assert!(refused > 1, "a cut level and the exhausted sector");
    }
    assert!(
        lowest_of_spin_with(&ctx, &h, Sector { alpha: 2, beta: 2 }, 0, Solver::Direct).is_err()
    );
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let h = random_hamiltonian(6, 31);
    let sector = Sector { alpha: 3, beta: 3 };
    let solve = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let states = roots_with(&ctx, &h, sector, 3, Solver::Direct).unwrap();
                let spin = lowest_of_spin_with(&ctx, &h, sector, 2, Solver::Direct).unwrap();
                let one =
                    one_particle_density_with(&ctx, 6, sector, &states[0], Solver::Direct).unwrap();
                let two =
                    two_particle_density_with(&ctx, 6, sector, &states[0], Solver::Direct).unwrap();
                let s2 = super::super::spin_squared(&ctx, 6, sector, &states[0], Solver::Direct)
                    .unwrap();
                (states, spin, one, two, s2)
            })
    };
    let (states, spin, one, two, s2) = solve(1);
    for threads in [2, 5] {
        let (other_states, other_spin, other_one, other_two, other_s2) = solve(threads);
        for (a, b) in states.iter().zip(&other_states) {
            assert_eq!(a.energy.to_bits(), b.energy.to_bits());
            assert_eq!(a.coefficients, b.coefficients);
            assert_eq!(a.residual_norm.to_bits(), b.residual_norm.to_bits());
        }
        for (a, b) in spin.iter().zip(&other_spin) {
            assert_eq!(a.reference.coefficients, b.reference.coefficients);
            assert_eq!(a.spin_squared.to_bits(), b.spin_squared.to_bits());
        }
        assert_eq!(one.alpha.as_slice(), other_one.alpha.as_slice());
        assert_eq!(one.beta.as_slice(), other_one.beta.as_slice());
        assert_eq!(two, other_two);
        assert_eq!(s2.to_bits(), other_s2.to_bits());
    }
}

#[test]
fn auto_is_the_dense_solver_bit_for_bit_up_to_its_ceiling() {
    let ctx = Ctx::new();
    for (m, sector, seed) in CASES {
        let h = random_hamiltonian(m, seed);
        assert!(!Solver::Auto.is_direct(m, sector).unwrap());
        let dense = run(&ctx, &h, sector).unwrap();
        let auto = lowest_with(&ctx, &h, sector, Solver::Auto).unwrap();
        assert_eq!(auto.energy.to_bits(), dense.energy.to_bits());
        assert_eq!(auto.coefficients, dense.coefficients);
        let explicit = lowest_with(&ctx, &h, sector, Solver::Dense).unwrap();
        assert_eq!(explicit.coefficients, dense.coefficients);
        let auto = two_particle_density_with(&ctx, m, sector, &dense, Solver::Auto).unwrap();
        assert_eq!(auto, two_particle_density(&ctx, m, sector, &dense).unwrap());
    }
    // CAS(10,8) is 3136 determinants, at the dense side of the ceiling;
    // CAS(8,8) is 4900, the first sector that goes direct. Decided from the
    // counts, without solving either.
    assert!(
        !Solver::Auto
            .is_direct(8, Sector { alpha: 5, beta: 5 })
            .unwrap()
    );
    assert!(
        Solver::Auto
            .is_direct(8, Sector { alpha: 4, beta: 4 })
            .unwrap()
    );
    assert!(
        !Solver::Dense
            .is_direct(8, Sector { alpha: 4, beta: 4 })
            .unwrap()
    );
    for name in ["auto", "dense", "direct", "Direct"] {
        assert_eq!(
            Solver::parse(name).unwrap().name(),
            name.to_ascii_lowercase()
        );
    }
    assert!(Solver::parse("davidson").is_none());
}

#[test]
fn admission_is_the_formula_and_a_small_budget_is_refused() {
    // CAS(4,4): D = 36, six strings a spin with six excitations each.
    let sector = Sector { alpha: 2, beta: 2 };
    let tables = 6 * 4 + 6 * 6 * 14 + 7 * 8 + 6 * (1 + 4 + 1) * 24 + 6 * 576;
    let expected = |roots: u64| -> u64 {
        let bytes = 8 * 36 * (2 * SUBSPACE_PER_ROOT as u64 * roots + 2) + tables + 24 * 256 + 4096;
        bytes.div_ceil(1 << 20) << 20
    };
    assert_eq!(workspace_bytes(4, sector, 1).unwrap(), expected(1));
    assert_eq!(workspace_bytes(4, sector, 3).unwrap(), expected(3));
    // The figures the documentation quotes, from the formula alone.
    let gib = |bytes: u64| bytes as f64 / (1_u64 << 30) as f64;
    let cas = |n: usize, m: usize| {
        workspace_bytes(
            m,
            Sector {
                alpha: n / 2,
                beta: n / 2,
            },
            1,
        )
        .unwrap()
    };
    assert!(gib(cas(14, 14)) < 1.0, "{}", gib(cas(14, 14)));
    assert!(cas(16, 15) < 4 << 30, "{}", gib(cas(16, 15)));
    assert!(cas(16, 16) > 4 << 30, "{}", gib(cas(16, 16)));
    assert!(gib(cas(16, 16)) < 13.0, "{}", gib(cas(16, 16)));

    let h = random_hamiltonian(4, 7);
    let small = Ctx::new().with_memory_limit(1 << 19);
    let refused = lowest_with(&small, &h, sector, Solver::Direct).unwrap_err();
    assert_eq!(refused.code(), "MEM_EXCEEDED");
    let refused = lowest_of_spin_with(&small, &h, sector, 2, Solver::Direct).unwrap_err();
    assert_eq!(refused.code(), "MEM_EXCEEDED");
    let state = run(&Ctx::new(), &h, sector).unwrap();
    let refused = two_particle_density_with(&small, 4, sector, &state, Solver::Direct).unwrap_err();
    assert_eq!(refused.code(), "MEM_EXCEEDED");
    // The budget the formula names admits it.
    let enough = Ctx::new().with_memory_limit(expected(1));
    lowest_with(&enough, &h, sector, Solver::Direct).unwrap();
    assert_eq!(enough.memory().used(), 0);

    // Above the addressing: refused by name, before any allocation.
    let over = workspace_bytes(
        32,
        Sector {
            alpha: 16,
            beta: 16,
        },
        1,
    )
    .unwrap_err();
    assert_eq!(over.code(), "UNSUPPORTED");
}

#[test]
fn malformed_wavefunctions_are_refused_by_the_table_contractions() {
    let ctx = Ctx::new();
    let sector = Sector { alpha: 1, beta: 1 };
    let h = random_hamiltonian(2, 3);
    let good = run(&ctx, &h, sector).unwrap();
    let mut short = good.clone();
    short.coefficients.pop();
    let mut scaled = good.clone();
    scaled.coefficients[0] += 0.5;
    let mut reordered = good.clone();
    reordered.determinants.swap(0, 1);
    let mut poisoned = good;
    poisoned.coefficients[1] = f64::NAN;
    for bad in [short, scaled, reordered, poisoned] {
        let error = two_particle_density_with(&ctx, 2, sector, &bad, Solver::Direct).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        let error = one_particle_density_with(&ctx, 2, sector, &bad, Solver::Direct).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}

#[test]
fn the_tables_stay_inside_their_admitted_bound_and_the_iteration_is_short() {
    let ctx = Ctx::new();
    for (m, sector, seed) in CASES {
        let h = random_hamiltonian(m, seed);
        let space = Space::new(m, sector, true).unwrap();
        let tables = Tables::new(&ctx, &space, &h).unwrap();
        let bound = |k: usize| {
            binomial(m, k) * (1 + (k * (m - k)) as u128 + binomial(k, 2) * binomial(m - k, 2))
        };
        let admitted = if sector.alpha == sector.beta {
            bound(sector.alpha)
        } else {
            bound(sector.alpha) + bound(sector.beta)
        };
        assert!(tables.stored() as u128 <= admitted, "{sector:?}");
        let operator = Operator::hamiltonian(&space, &tables, &h, 0.0);
        let diagonal = operator.diagonal();
        // The diagonal is the dense matrix's, in the string-pair layout.
        let d = dimension(m, sector).unwrap();
        let states = determinants(m, sector, d);
        let matrix = build(&ctx, &h.one_body, &h.two_body, &states).unwrap();
        let dense: Vec<f64> = (0..d).map(|i| matrix.get(i, i)).collect();
        for (a, b) in space.ordered(&diagonal).iter().zip(&dense) {
            // `ordered` carries the phase; a diagonal has none.
            assert!((a.abs() - b.abs()).abs() < 1e-12);
        }
        let started = std::time::Instant::now();
        let found = davidson::solve(
            &ctx,
            &operator,
            &diagonal,
            1,
            Vec::new(),
            RESIDUAL_TOLERANCE,
            MAX_ITERATIONS,
        )
        .unwrap();
        println!(
            "CAS({},{m}) ({},{}) D = {d}: {} iterations, {} products, {:.1} ms",
            sector.alpha + sector.beta,
            sector.alpha,
            sector.beta,
            found.iterations,
            found.products,
            started.elapsed().as_secs_f64() * 1e3
        );
        assert!(found.iterations < 60);
    }
}
