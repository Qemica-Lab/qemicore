//! Independent finite-dimensional functionals, without molecular setup or data.
use qemicore_common::{Result, ctx::Ctx, units::Energy};
use qemicore_ints::Repulsion;
use qemicore_mol::Occupation;
use qemicore_scf::{
    driver::density_from_coefficients,
    finite_basis::{self as fb, contributed as c},
    fock::{Contribution, Density, Evaluated, FockContribution},
    soscf::SecondOrderMode,
    stability::StabilityMode,
};
use qemicore_tensor::dense::Matrix;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

struct Term<F> {
    name: &'static str,
    hybrid: f64,
    fraction_calls: AtomicUsize,
    evaluations: AtomicUsize,
    call: F,
}
impl<F> Term<F> {
    fn new(hybrid: f64, call: F) -> Self {
        Self {
            name: "native-test-functional",
            hybrid,
            fraction_calls: AtomicUsize::new(0),
            evaluations: AtomicUsize::new(0),
            call,
        }
    }
}
impl<F> FockContribution for Term<F>
where
    F: Fn(&Ctx, &Density<'_>) -> Result<Evaluated> + Send + Sync,
{
    fn name(&self) -> &'static str {
        self.name
    }
    fn exact_exchange(&self) -> f64 {
        self.fraction_calls.fetch_add(1, Ordering::SeqCst);
        self.hybrid
    }
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        self.evaluations.fetch_add(1, Ordering::SeqCst);
        (self.call)(ctx, density)
    }
}
struct Problem {
    s: Matrix<f64>,
    h: Matrix<f64>,
    eri: Repulsion,
}
impl Problem {
    fn two() -> Self {
        Self {
            s: Matrix::identity(2),
            h: diagonal(&[-1., 0.5]),
            eri: Repulsion::Dense(vec![0.; 16]),
        }
    }
    fn borrowed(&self) -> fb::Hamiltonian<'_> {
        fb::Hamiltonian {
            overlap: &self.s,
            core: &self.h,
            interaction: &self.eri,
            constant: Energy::hartree(0.25),
        }
    }
}
fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut a = Matrix::zeros(values.len(), values.len());
    for (i, &v) in values.iter().enumerate() {
        a.set(i, i, v);
    }
    a
}
fn settings() -> c::Settings {
    let mut s = c::Settings::default();
    s.scf.convergence = 1e-10;
    s
}
fn zero(ctx: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
    ctx.check_cancelled()?;
    Ok(Evaluated {
        energy: 0.,
        fock: None,
    })
}
fn trace(p: &Matrix<f64>, v: &Matrix<f64>) -> f64 {
    p.as_slice()
        .iter()
        .zip(v.as_slice())
        .map(|(a, b)| a * b)
        .sum()
}
fn scaled(p: &Matrix<f64>, factor: f64) -> Matrix<f64> {
    Matrix::from_col_major(
        p.rows(),
        p.cols(),
        p.as_slice().iter().map(|v| factor * v).collect(),
    )
    .unwrap()
}
fn coherent(frame: &Matrix<f64>, p: &Matrix<f64>, occupied: usize, scale: f64) {
    assert!(
        density_from_coefficients(frame, occupied, frame.rows(), scale)
            .axpy(-1., p)
            .unwrap()
            .max_abs()
            < 1e-9
    );
}

#[test]
fn linear_energy_is_not_half_a_fock_trace_and_is_metric_covariant() {
    let v0 = Matrix::from_col_major(2, 2, vec![0.1, 0.2, 0.2, -0.1]).unwrap();
    let transform = Matrix::from_col_major(2, 2, vec![1.2, 0., 0.2, 0.8]).unwrap();
    let mut energy: Option<f64> = None;
    for t in [&Matrix::identity(2), &transform] {
        let mut p = Problem::two();
        p.s = t.transpose().matmul(t).unwrap();
        p.h = t.transpose().matmul(&p.h).unwrap().matmul(t).unwrap();
        let v = t.transpose().matmul(&v0).unwrap().matmul(t).unwrap();
        let term = Term::new(1., |_: &Ctx, density: &Density<'_>| {
            let Density::Restricted(p) = density else {
                panic!("spin-summed input required")
            };
            Ok(Evaluated {
                energy: trace(p, &v),
                fock: Some(Contribution::Restricted(v.clone())),
            })
        });
        let r = c::run_rhf(&Ctx::new(), p.borrowed(), 1, settings(), None, &term).unwrap();
        // Twice the lower eigenvalue of [-0.9,0.2;0.2,0.4], plus E0.
        let expected = -0.5 - (1.3_f64.powi(2) + 4. * 0.2_f64.powi(2)).sqrt() + 0.25;
        assert!((r.scf.energy_total - expected).abs() < 1e-10);
        if let Some(old) = energy {
            assert!((r.scf.energy_total - old).abs() < 1e-10);
        }
        energy = Some(r.scf.energy_total);
        coherent(&r.scf.coefficients, &r.scf.density, 1, 2.);
        assert_eq!(r.contribution.name, "native-test-functional");
        assert_eq!(term.fraction_calls.load(Ordering::SeqCst), 1);
        assert!(r.scf.stability.is_none());
        assert!(
            r.scf
                .budget
                .omitted
                .iter()
                .any(|v| v.contains("contribution"))
        );
        assert!(!r.scf.budget.total().0.is_finite());
    }
}

#[test]
fn independent_spin_potentials_cover_empty_partial_and_full_channels() {
    let p = Problem::two();
    let va = Matrix::from_col_major(2, 2, vec![0.1, 0.2, 0.2, -0.1]).unwrap();
    let vb = Matrix::from_col_major(2, 2, vec![0., -0.15, -0.15, 0.]).unwrap();
    let ea = [
        -0.25 - (1.85_f64).sqrt() / 2.,
        -0.25 + (1.85_f64).sqrt() / 2.,
    ];
    let eb = [
        -0.25 - (2.34_f64).sqrt() / 2.,
        -0.25 + (2.34_f64).sqrt() / 2.,
    ];
    for [alpha, beta] in [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]] {
        let term = Term::new(1., |_: &Ctx, density: &Density<'_>| {
            let Density::Unrestricted { alpha, beta } = density else {
                panic!("spin blocks required")
            };
            Ok(Evaluated {
                energy: trace(alpha, &va) + trace(beta, &vb),
                fock: Some(Contribution::Unrestricted {
                    alpha: va.clone(),
                    beta: vb.clone(),
                }),
            })
        });
        let r = c::run_uhf(
            &Ctx::new(),
            p.borrowed(),
            Occupation { alpha, beta },
            settings(),
            None,
            &term,
        )
        .unwrap();
        let expected = ea[..alpha].iter().sum::<f64>() + eb[..beta].iter().sum::<f64>() + 0.25;
        assert!((r.scf.energy_total - expected).abs() < 1e-10);
        coherent(&r.scf.alpha.coefficients, &r.scf.alpha.density, alpha, 1.);
        coherent(&r.scf.beta.coefficients, &r.scf.beta.density, beta, 1.);
        if alpha == 1 && beta == 1 {
            assert!(r.scf.s_squared > 0.);
        }
        if beta == 0 {
            assert!(r.scf.beta.homo().is_none());
        }
    }
}

#[test]
fn pure_hartree_hybrid_and_full_exchange_keep_their_independent_energy_factors() {
    let p = Problem {
        s: Matrix::identity(1),
        h: diagonal(&[-1.2]),
        eri: Repulsion::Dense(vec![0.7]),
    };
    for fraction in [0., 0.25, 1.] {
        let term = Term::new(fraction, |_: &Ctx, _: &Density<'_>| {
            Ok(Evaluated {
                energy: 0.125,
                fock: None,
            })
        });
        let r = c::run_rhf(&Ctx::new(), p.borrowed(), 1, settings(), None, &term).unwrap();
        assert!((r.scf.energy_total - (-2.4 + 0.7 * (2. - fraction) + 0.375)).abs() < 1e-12);
        assert!((r.scf.orbital_energies[0] - (-1.2 + 0.7 * (2. - fraction))).abs() < 1e-12);
        let u = c::run_uhf(
            &Ctx::new(),
            p.borrowed(),
            Occupation { alpha: 1, beta: 0 },
            settings(),
            None,
            &term,
        )
        .unwrap();
        assert!((u.scf.energy_total - (-1.2 + 0.35 * (1. - fraction) + 0.375)).abs() < 1e-12);
        assert!((u.scf.alpha.orbital_energies[0] - (-1.2 + 0.7 * (1. - fraction))).abs() < 1e-12);
        assert_eq!(term.fraction_calls.load(Ordering::SeqCst), 2);
        assert_eq!(r.contribution.exact_exchange.to_bits(), fraction.to_bits());
    }
}

#[test]
fn nonlinear_density_functional_has_the_expected_spin_factors() {
    let p = Problem::two();
    let term = Term::new(1., |_: &Ctx, d: &Density<'_>| {
        Ok(match d {
            Density::Restricted(p) => Evaluated {
                energy: 0.025 * trace(p, p),
                fock: Some(Contribution::Restricted(scaled(p, 0.05))),
            },
            Density::Unrestricted { alpha, beta } => Evaluated {
                energy: 0.05 * (trace(alpha, alpha) + trace(beta, beta)),
                fock: Some(Contribution::Unrestricted {
                    alpha: scaled(alpha, 0.1),
                    beta: scaled(beta, 0.1),
                }),
            },
        })
    });
    let r = c::run_rhf(&Ctx::new(), p.borrowed(), 1, settings(), None, &term).unwrap();
    let u = c::run_uhf(
        &Ctx::new(),
        p.borrowed(),
        Occupation { alpha: 1, beta: 1 },
        settings(),
        None,
        &term,
    )
    .unwrap();
    assert!((r.scf.energy_total - (-2. + 0.1 + 0.25)).abs() < 1e-12);
    assert_eq!(r.scf.energy_total.to_bits(), u.scf.energy_total.to_bits());
    assert!((r.scf.orbital_energies[0] + 0.9).abs() < 1e-12);
}

#[test]
fn zero_term_keeps_native_hf_bits_and_worker_identity() {
    let p = Problem::two();
    let mut reference = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let bits = pool.install(|| {
            let mut bits = Vec::new();
            for occupied in 0..=2 {
                let term = Term::new(1., zero);
                let r = c::run_rhf(&Ctx::new(), p.borrowed(), occupied, settings(), None, &term)
                    .unwrap();
                let hf =
                    fb::run_rhf(&Ctx::new(), p.borrowed(), occupied, settings().scf, None).unwrap();
                assert_eq!(r.scf.energy_total.to_bits(), hf.energy_total.to_bits());
                assert_eq!(r.scf.coefficients.as_slice(), hf.coefficients.as_slice());
                bits.push(r.scf.energy_total.to_bits());
                bits.extend(
                    r.scf
                        .coefficients
                        .as_slice()
                        .iter()
                        .chain(r.scf.density.as_slice())
                        .map(|v| v.to_bits()),
                );
            }
            bits
        });
        if let Some(old) = &reference {
            assert_eq!(old, &bits);
        } else {
            reference = Some(bits);
        }
    }
}

#[test]
fn malformed_energy_potential_and_restricted_spin_outputs_are_refused() {
    let p = Problem::two();
    for kind in 0..8 {
        let term = Term::new(1., move |_: &Ctx, _: &Density<'_>| {
            let mut matrix = Matrix::zeros(2, 2);
            let fock = match kind {
                2 => Some(Contribution::Restricted(Matrix::zeros(1, 1))),
                3 => {
                    matrix.set(0, 1, 0.1);
                    Some(Contribution::Restricted(matrix))
                }
                4 => {
                    matrix.set(0, 0, f64::NAN);
                    Some(Contribution::Restricted(matrix))
                }
                5..=7 => Some(Contribution::Unrestricted {
                    alpha: matrix,
                    beta: match kind {
                        5 => Matrix::identity(2),
                        6 => Matrix::zeros(1, 1),
                        _ => diagonal(&[0., f64::INFINITY]),
                    },
                }),
                _ => None,
            };
            Ok(Evaluated {
                energy: match kind {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    _ => 0.,
                },
                fock,
            })
        });
        let ctx = Ctx::new();
        assert_eq!(
            c::run_rhf(&ctx, p.borrowed(), 1, settings(), None, &term)
                .unwrap_err()
                .code(),
            "NUMERIC",
            "kind {kind}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_fraction_identity_and_response_controls_do_not_evaluate_the_callback() {
    let p = Problem::two();
    for fraction in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        let term = Term::new(fraction, zero);
        assert_eq!(
            c::run_rhf(&Ctx::new(), p.borrowed(), 1, settings(), None, &term)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(term.evaluations.load(Ordering::SeqCst), 0);
    }
    let mut term = Term::new(1., zero);
    term.name = " ";
    assert!(c::run_rhf(&Ctx::new(), p.borrowed(), 1, settings(), None, &term).is_err());
    let term = Term::new(1., zero);
    for (newton, stability) in [
        (SecondOrderMode::Always, StabilityMode::Off),
        (SecondOrderMode::OnStall, StabilityMode::Off),
        (SecondOrderMode::Off, StabilityMode::Check),
        (SecondOrderMode::Off, StabilityMode::Follow),
    ] {
        let mut s = settings();
        s.scf.second_order.mode = newton;
        s.scf.stability.mode = stability;
        assert!(c::workspace_bytes(2, s).is_err());
        assert_eq!(
            c::run_rhf(&Ctx::new(), p.borrowed(), 1, s, None, &term)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(term.evaluations.load(Ordering::SeqCst), 0);
}

#[test]
fn exact_short_occupied_and_isolated_callback_admission() {
    let p = Problem::two();
    for history in [8, 512] {
        let mut s = settings();
        s.scf.diis_space = history;
        s.contribution_workspace_bytes = 1 << 20;
        s.scf.provider_workspace_bytes = 2 << 20;
        let bytes = c::workspace_bytes(2, s).unwrap();
        let term = Term::new(1., |ctx: &Ctx, d: &Density<'_>| {
            assert_eq!(ctx.memory().limit(), 2 << 20);
            zero(ctx, d)
        });
        let ctx = Ctx::new().with_memory_limit(bytes);
        c::run_rhf(&ctx, p.borrowed(), 1, s, None, &term).unwrap();
        assert_eq!(ctx.memory().used(), 0);
        let calls = term.evaluations.load(Ordering::SeqCst);
        for limit in [bytes - 1, bytes] {
            let ctx = Ctx::new().with_memory_limit(limit);
            let occupied = u64::from(limit == bytes);
            ctx.memory().reserve(occupied).unwrap();
            assert_eq!(
                c::run_rhf(&ctx, p.borrowed(), 1, s, None, &term)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), occupied);
            ctx.memory().release(occupied);
        }
        assert_eq!(term.evaluations.load(Ordering::SeqCst), calls);
        let excessive = Term::new(1., |ctx: &Ctx, d: &Density<'_>| {
            ctx.memory().check(ctx.memory().limit() + 1)?;
            zero(ctx, d)
        });
        assert_eq!(
            c::run_rhf(&ctx, p.borrowed(), 1, s, None, &excessive)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut s = settings();
    s.contribution_workspace_bytes = u64::MAX;
    assert!(c::workspace_bytes(2, s).is_err());
    assert!(c::workspace_bytes(usize::MAX, settings()).is_err());
}

#[test]
fn cancellation_and_retained_callback_contexts_preserve_parent_ownership() {
    let p = Problem::two();
    let calls = AtomicUsize::new(0);
    let term = Term::new(1., |ctx: &Ctx, d: &Density<'_>| {
        if calls.fetch_add(1, Ordering::SeqCst) == 1 {
            ctx.cancel_token().cancel();
        }
        zero(ctx, d)
    });
    let ctx = Ctx::new();
    assert_eq!(
        c::run_rhf(&ctx, p.borrowed(), 1, settings(), None, &term)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(ctx.memory().used(), 0);
    let retained = Mutex::new(None);
    let term = Term::new(1., |ctx: &Ctx, d: &Density<'_>| {
        *retained.lock().unwrap() = Some(ctx.clone());
        zero(ctx, d)
    });
    let bytes = c::workspace_bytes(2, settings()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    c::run_rhf(&ctx, p.borrowed(), 1, settings(), None, &term).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    drop(retained.lock().unwrap().take());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn projected_guesses_keep_the_converged_contributed_occupation() {
    let p = Problem {
        s: diagonal(&[1., 1., 0.]),
        h: diagonal(&[-1., 0.5, 0.]),
        eri: Repulsion::Dense(vec![0.; 81]),
    };
    let v = diagonal(&[0.1, 0.2, 0.]);
    let term = Term::new(1., |_: &Ctx, d: &Density<'_>| {
        let density = d.total()?;
        Ok(Evaluated {
            energy: trace(&density, &v),
            fock: Some(Contribution::Unrestricted {
                alpha: v.clone(),
                beta: v.clone(),
            }),
        })
    });
    let guess = Matrix::from_col_major(3, 2, vec![0., 1., 0., 1., 0., 0.]).unwrap();
    let mut s = settings();
    s.scf.level_shift = Energy::hartree(3.);
    let r = c::run_rhf(&Ctx::new(), p.borrowed(), 1, s, Some(&guess), &term).unwrap();
    assert!((r.scf.energy_total - 1.65).abs() < 1e-12);
    assert_eq!(r.scf.orbital_energies, [0.7, -0.9]);
    coherent(&r.scf.coefficients, &r.scf.density, 1, 2.);
    let u = c::run_uhf(
        &Ctx::new(),
        p.borrowed(),
        Occupation { alpha: 1, beta: 0 },
        s,
        Some([&guess, &guess]),
        &term,
    )
    .unwrap();
    assert!((u.scf.energy_total - 0.95).abs() < 1e-12);
    coherent(&u.scf.alpha.coefficients, &u.scf.alpha.density, 1, 1.);
    let calls = term.evaluations.load(Ordering::SeqCst);
    assert!(
        c::run_rhf(
            &Ctx::new(),
            p.borrowed(),
            1,
            s,
            Some(&Matrix::identity(3)),
            &term
        )
        .is_err()
    );
    assert_eq!(term.evaluations.load(Ordering::SeqCst), calls);
}
