//! Native determinant-sector CI, checked independently through Pauli matrices.
//! Synthetic Hamiltonians/closed forms use no external code or benchmark data.

use qemicore_common::ctx::Ctx;
use qemicore_corr::{
    active::ActiveHamiltonian,
    casci::{self, Sector},
};
use qemicore_ops::{fock, jordan_wigner};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

fn number(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap())
}

fn model(n: usize) -> ActiveHamiltonian {
    let mut one_body = Matrix::square(n);
    let mut factor = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            one_body.set(
                p,
                q,
                if p == q {
                    -0.8 + 0.4 * number(p)
                } else {
                    0.03 * number(p + q + 1)
                },
            );
            factor.set(p, q, 0.1 * number(p.min(q) * n + p.max(q) + 1));
        }
    }
    let mut two_body = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    two_body[((p * n + q) * n + r) * n + s] = factor.get(p, q) * factor.get(r, s);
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

#[test]
fn every_small_particle_sector_matches_independent_pauli_diagonalization() {
    let ctx = Ctx::new();
    for n in 1..=4 {
        let h = model(n);
        let pauli = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).unwrap();
        let full = pauli.to_matrix().unwrap();
        for alpha in 0..=n {
            for beta in 0..=alpha {
                let sector = Sector { alpha, beta };
                let reference = casci::run(&ctx, &h, sector).unwrap();
                let (energy, _) =
                    fock::ground_state_in_sector(&ctx, &pauli, alpha + beta, alpha - beta).unwrap();
                assert!(
                    (reference.active_energy - energy).abs() < 1e-10,
                    "{n}/{sector:?}"
                );
                assert!((reference.energy - energy - h.core_energy).abs() < 1e-10);
                assert_eq!(
                    reference.determinants.len(),
                    casci::dimension(n, sector).unwrap()
                );
                assert!(reference.determinants.windows(2).all(|w| w[0] < w[1]));
                assert!(reference.residual_norm < 1e-11);
                assert!(reference.norm_error < 1e-12);
                // Apply a separately built full-Fock Hamiltonian to the native
                // sector vector, including rows outside that sector.
                for row in 0..full.rows() {
                    let mut actual = 0.0;
                    let mut expected = 0.0;
                    for (&state, &c) in reference.determinants.iter().zip(&reference.coefficients) {
                        let index = usize::try_from(state).unwrap();
                        actual += full.get(row, index) * c;
                        if row == index {
                            expected = energy * c;
                        }
                    }
                    assert!((actual - expected).abs() < 1e-10);
                }
                let flipped = casci::run(
                    &ctx,
                    &h,
                    Sector {
                        alpha: beta,
                        beta: alpha,
                    },
                )
                .unwrap();
                assert!((flipped.active_energy - reference.active_energy).abs() < 1e-10);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn hubbard_dimer_closed_form_and_core_offset_are_independent_of_oracle() {
    let mut h = ActiveHamiltonian {
        one_body: Matrix::square(2),
        two_body: vec![0.0; 16],
        core_energy: 1.25,
    };
    h.one_body.set(0, 1, -0.3);
    h.one_body.set(1, 0, -0.3);
    h.two_body[0] = 0.7;
    h.two_body[15] = 0.7;
    let reference = casci::run(&Ctx::new(), &h, Sector { alpha: 1, beta: 1 }).unwrap();
    let expected = (0.7 - (0.49_f64 + 16.0 * 0.09).sqrt()) / 2.0;
    assert!((reference.active_energy - expected).abs() < 1e-13);
    assert!((reference.energy - expected - 1.25).abs() < 1e-13);
    assert_eq!(reference.determinants, [3, 6, 9, 12]);
    assert_eq!(
        casci::run(&Ctx::new(), &h, Sector { alpha: 2, beta: 0 })
            .unwrap()
            .active_energy
            .to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn empty_full_and_high_bit_sectors_do_not_enumerate_full_fock_space() {
    let empty = model(0);
    let r = casci::run(&Ctx::new(), &empty, Sector { alpha: 0, beta: 0 }).unwrap();
    assert_eq!(r.determinants, [0]);
    assert_eq!(r.coefficients, [1.0]);
    assert_eq!(r.active_energy.to_bits(), 0.0_f64.to_bits());
    assert_eq!(r.energy.to_bits(), empty.core_energy.to_bits());
    // The 64th spin bit is occupied, while the sector has just one state.
    let h = ActiveHamiltonian {
        one_body: Matrix::identity(32),
        two_body: vec![0.0; 32_usize.pow(4)],
        core_energy: 0.5,
    };
    let r = casci::run(
        &Ctx::new(),
        &h,
        Sector {
            alpha: 32,
            beta: 32,
        },
    )
    .unwrap();
    assert_eq!(r.determinants, [u64::MAX]);
    assert_eq!(r.active_energy.to_bits(), 64.0_f64.to_bits());
    assert_eq!(r.energy.to_bits(), 64.5_f64.to_bits());
}

#[test]
fn small_and_large_scales_preserve_the_eigenproblem() {
    let ctx = Ctx::new();
    let sector = Sector { alpha: 1, beta: 1 };
    let h = model(2);
    let baseline = casci::run(&ctx, &h, sector).unwrap();
    for scale in [1e-100, 1e100] {
        let mut scaled = h.clone();
        for p in 0..2 {
            for q in 0..2 {
                scaled.one_body.set(p, q, h.one_body.get(p, q) * scale);
            }
        }
        for v in &mut scaled.two_body {
            *v *= scale;
        }
        scaled.core_energy *= scale;
        let r = casci::run(&ctx, &scaled, sector).unwrap();
        assert!((r.energy / scale - baseline.energy).abs() < 1e-12);
        assert!(r.residual_norm / scale < 1e-12);
    }
}

#[test]
fn malformed_inputs_and_finite_overflow_are_refused() {
    let ctx = Ctx::new();
    let h = model(2);
    let sector = Sector { alpha: 1, beta: 1 };
    for (n, s) in [
        (33, sector),
        (
            2,
            Sector {
                alpha: usize::MAX,
                beta: 0,
            },
        ),
        (
            32,
            Sector {
                alpha: 16,
                beta: 16,
            },
        ),
    ] {
        assert_eq!(casci::dimension(n, s).unwrap_err().code(), "INVALID_INPUT");
    }
    for mutation in 0..6 {
        let mut bad = h.clone();
        match mutation {
            0 => {
                bad.two_body.pop();
            }
            1 => bad.one_body = Matrix::zeros(2, 3),
            2 => bad.core_energy = f64::NAN,
            3 => bad.one_body.set(0, 1, f64::INFINITY),
            4 => bad.one_body.set(0, 1, 0.8),
            _ => bad.two_body[1] += 0.2,
        }
        assert_eq!(
            casci::run(&ctx, &bad, sector).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let overflow = ActiveHamiltonian {
        one_body: Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap(),
        two_body: vec![0.0],
        core_energy: 0.0,
    };
    assert_eq!(
        casci::run(&ctx, &overflow, sector).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_live_memory_admission_and_cancellation() {
    let h = model(2);
    let sector = Sector { alpha: 1, beta: 1 };
    let bytes = casci::workspace_bytes(2, sector).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(casci::run(&ctx, &h, sector).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        casci::run(&short, &h, sector).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    let held = Reservation::new(&ctx, bytes).unwrap();
    assert_eq!(
        casci::run(&ctx, &h, sector).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), bytes);
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(
        casci::run(&ctx, &h, sector).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn worker_count_does_not_change_energy_vector_or_diagnostics() {
    let h = model(3);
    let sector = Sector { alpha: 2, beta: 1 };
    let bits = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let r = casci::run(&Ctx::new(), &h, sector).unwrap();
                (
                    r.determinants,
                    r.coefficients
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    [
                        r.active_energy.to_bits(),
                        r.energy.to_bits(),
                        r.residual_norm.to_bits(),
                        r.norm_error.to_bits(),
                    ],
                )
            })
    };
    assert_eq!(bits(1), bits(2));
    assert_eq!(bits(1), bits(8));
}
