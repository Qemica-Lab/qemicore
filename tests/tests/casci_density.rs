//! Native active one-particle density: independent algebraic witnesses only.
//! No external implementation or benchmark data is used.

use qemicore_common::ctx::Ctx;
use qemicore_corr::{
    active::ActiveHamiltonian,
    casci::{self, Reference, Sector},
};
use qemicore_ops::jordan_wigner;
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

fn reference(states: Vec<u64>, coefficients: Vec<f64>) -> Reference {
    // These fields deliberately carry no eigenstate evidence. A density is
    // defined for any normalized vector in the declared sector.
    Reference {
        active_energy: f64::NAN,
        energy: f64::NAN,
        determinants: states,
        coefficients,
        residual_norm: f64::NAN,
        norm_error: f64::NAN,
    }
}

fn number(value: usize) -> f64 {
    f64::from(u32::try_from(value).unwrap())
}

fn arbitrary(n: usize, sector: Sector) -> Reference {
    let states: Vec<_> = (0_u64..1_u64 << (2 * n))
        .filter(|state| {
            let alpha = (0..n).filter(|p| state & (1 << (2 * p)) != 0).count();
            let beta = (0..n).filter(|p| state & (1 << (2 * p + 1)) != 0).count();
            alpha == sector.alpha && beta == sector.beta
        })
        .collect();
    let mut coefficients: Vec<_> = (0..states.len())
        .map(|i| (number(i + 1) * 0.7).sin())
        .collect();
    let norm = coefficients.iter().map(|c| c * c).sum::<f64>().sqrt();
    for c in &mut coefficients {
        *c /= norm;
    }
    reference(states, coefficients)
}

fn model() -> ActiveHamiltonian {
    let mut two_body = vec![0.0; 16];
    two_body[0] = 0.7;
    two_body[15] = 0.7;
    ActiveHamiltonian {
        one_body: Matrix::from_col_major(2, 2, vec![-0.2, -0.3, -0.3, 0.1]).unwrap(),
        two_body,
        core_energy: 1.25,
    }
}

#[test]
fn coherent_determinants_resolve_both_spin_blocks_and_fermion_signs() {
    let ctx = Ctx::new();
    let sector = Sector { alpha: 1, beta: 1 };
    for (coefficients, expected_alpha, expected_beta) in [
        (
            vec![0.6, 0.8, 0.0, 0.0],
            [0.36, -0.48, -0.48, 0.64],
            [1.0, 0.0, 0.0, 0.0],
        ),
        (
            vec![0.6, 0.0, 0.8, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.36, 0.48, 0.48, 0.64],
        ),
    ] {
        let r = reference(vec![3, 6, 9, 12], coefficients);
        let density = casci::one_particle_density(&ctx, 2, sector, &r).unwrap();
        for (block, expected) in [
            (&density.alpha, expected_alpha),
            (&density.beta, expected_beta),
        ] {
            for (&actual, wanted) in block.as_slice().iter().zip(expected) {
                assert!((actual - wanted).abs() < 1e-14);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn every_small_sector_has_particle_traces_symmetry_and_fermion_occupations() {
    let ctx = Ctx::new();
    for n in 1..=3 {
        for alpha in 0..=n {
            for beta in 0..=n {
                let sector = Sector { alpha, beta };
                let r = arbitrary(n, sector);
                let density = casci::one_particle_density(&ctx, n, sector, &r).unwrap();
                for (block, count) in [(&density.alpha, alpha), (&density.beta, beta)] {
                    let trace: f64 = (0..n).map(|p| block.get(p, p)).sum();
                    assert!((trace - number(count)).abs() < 1e-12);
                    assert!(block.is_symmetric(1e-13));
                    let (occupations, _) = linalg::eigh(&ctx, block).unwrap();
                    assert!(
                        occupations
                            .iter()
                            .all(|&v| (-1e-12..=1.0 + 1e-12).contains(&v))
                    );
                }
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn spin_sum_matches_independent_pauli_expectations_for_every_one_body_entry() {
    let ctx = Ctx::new();
    let n = 3;
    for sector in [
        Sector { alpha: 1, beta: 1 },
        Sector { alpha: 2, beta: 1 },
        Sector { alpha: 1, beta: 2 },
    ] {
        let r = arbitrary(n, sector);
        let density = casci::one_particle_density(&ctx, n, sector, &r).unwrap();
        for p in 0..n {
            for q in 0..=p {
                let mut one_body = Matrix::square(n);
                one_body.set(p, q, 1.0);
                one_body.set(q, p, 1.0);
                let matrix = jordan_wigner::hamiltonian(&one_body, &vec![0.0; n.pow(4)])
                    .unwrap()
                    .to_matrix()
                    .unwrap();
                let mut expected = 0.0;
                for (&left, &a) in r.determinants.iter().zip(&r.coefficients) {
                    for (&right, &b) in r.determinants.iter().zip(&r.coefficients) {
                        expected += a
                            * b
                            * matrix.get(
                                usize::try_from(left).unwrap(),
                                usize::try_from(right).unwrap(),
                            );
                    }
                }
                let actual = (density.alpha.get(p, q) + density.beta.get(p, q))
                    * if p == q { 1.0 } else { 2.0 };
                assert!((actual - expected).abs() < 1e-12, "{sector:?}/{p}/{q}");
            }
        }
    }
}

#[test]
fn correlated_energy_derivative_matches_the_density_contraction() {
    let ctx = Ctx::new();
    let sector = Sector { alpha: 1, beta: 1 };
    let h = model();
    let r = casci::run(&ctx, &h, sector).unwrap();
    let density = casci::one_particle_density(&ctx, 2, sector, &r).unwrap();
    let direction = Matrix::from_col_major(2, 2, vec![0.4, -0.2, -0.2, -0.1]).unwrap();
    let expected: f64 = density
        .alpha
        .as_slice()
        .iter()
        .zip(density.beta.as_slice())
        .zip(direction.as_slice())
        .map(|((&a, &b), &v)| (a + b) * v)
        .sum();
    for step in [1e-4, 5e-5] {
        let mut plus = h.clone();
        let mut minus = h.clone();
        plus.one_body = h.one_body.axpy(step, &direction).unwrap();
        minus.one_body = h.one_body.axpy(-step, &direction).unwrap();
        let actual = (casci::run(&ctx, &plus, sector).unwrap().energy
            - casci::run(&ctx, &minus, sector).unwrap().energy)
            / (2.0 * step);
        assert!((actual - expected).abs() < 1e-8);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn vacuum_and_fully_occupied_high_bit_sector_have_exact_densities() {
    let ctx = Ctx::new();
    let vacuum = reference(vec![0], vec![1.0]);
    let density =
        casci::one_particle_density(&ctx, 0, Sector { alpha: 0, beta: 0 }, &vacuum).unwrap();
    assert!(density.alpha.as_slice().is_empty());
    assert!(density.beta.as_slice().is_empty());
    let full = reference(vec![u64::MAX], vec![1.0]);
    let density = casci::one_particle_density(
        &ctx,
        32,
        Sector {
            alpha: 32,
            beta: 32,
        },
        &full,
    )
    .unwrap();
    for block in [&density.alpha, &density.beta] {
        for p in 0..32 {
            for q in 0..32 {
                let expected: f64 = if p == q { 1.0 } else { 0.0 };
                assert_eq!(block.get(p, q).to_bits(), expected.to_bits());
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_mutable_reference_cannot_bypass_sector_or_normalization_checks() {
    let ctx = Ctx::new();
    let sector = Sector { alpha: 1, beta: 1 };
    let original = arbitrary(2, sector);
    for mutation in 0..10 {
        let mut r = original.clone();
        match mutation {
            0 => {
                r.coefficients.pop();
            }
            1 => {
                r.determinants.pop();
            }
            2 => r.determinants.swap(0, 1),
            3 => r.determinants[1] = r.determinants[0],
            4 => r.determinants[3] = 1 << 40,
            5 => r.coefficients[0] = f64::NAN,
            6 => r.coefficients[0] = f64::INFINITY,
            7 => r.coefficients.fill(0.0),
            8 => r.coefficients[0] = f64::MAX,
            _ => r.coefficients[0] = 2.0,
        }
        assert_eq!(
            casci::one_particle_density(&ctx, 2, sector, &r)
                .unwrap_err()
                .code(),
            "INVALID_INPUT",
            "mutation {mutation}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for (n, sector) in [
        (33, sector),
        (2, Sector { alpha: 3, beta: 0 }),
        (16, Sector { alpha: 8, beta: 8 }),
    ] {
        assert_eq!(
            casci::one_particle_density(&ctx, n, sector, &original)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    // A finite, normalized list from a different sector with the same length
    // cannot be relabelled merely because its dimensions agree.
    let alpha_only = arbitrary(2, Sector { alpha: 1, beta: 0 });
    assert_eq!(
        casci::one_particle_density(&ctx, 2, Sector { alpha: 0, beta: 1 }, &alpha_only)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn exact_short_held_admission_and_cancelled_handoff_release_workspace() {
    let sector = Sector { alpha: 1, beta: 1 };
    let r = arbitrary(2, sector);
    let bytes = casci::density_workspace_bytes(2, sector).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(casci::one_particle_density(&ctx, 2, sector, &r).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        casci::one_particle_density(&short, 2, sector, &r)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = Reservation::new(&ctx, bytes).unwrap();
    assert_eq!(
        casci::one_particle_density(&ctx, 2, sector, &r)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), bytes);
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(
        casci::one_particle_density(&ctx, 2, sector, &r)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn global_phase_and_one_two_eight_workers_preserve_density_bits() {
    let sector = Sector { alpha: 2, beta: 1 };
    let r = arbitrary(3, sector);
    let bits = |threads, flip| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut state = r.clone();
                if flip {
                    for c in &mut state.coefficients {
                        *c = -*c;
                    }
                }
                let density = casci::one_particle_density(&Ctx::new(), 3, sector, &state).unwrap();
                density
                    .alpha
                    .as_slice()
                    .iter()
                    .chain(density.beta.as_slice())
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            })
    };
    let expected = bits(1, false);
    for workers in [1, 2, 8] {
        assert_eq!(expected, bits(workers, false));
        assert_eq!(expected, bits(workers, true));
    }
}
