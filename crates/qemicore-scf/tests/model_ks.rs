//! Native valence bookkeeping and independently reconstructed contributed SCF.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
    ecp_library,
};
use qemicore_common::{Result, ctx::Ctx, schema::error_term::ConfidenceBasis};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening,
    relativistic::semilocal::Site,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{
    fock::{Contribution, Density, Evaluated, FockContribution},
    model::{
        self, extended,
        ks::{self, Settings, Spin},
    },
};
use qemicore_tensor::dense::Matrix;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

fn settings() -> Settings {
    Settings {
        model: extended::Settings {
            envelope: extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            },
            scf: model::Settings {
                convergence: 1e-11,
                max_iterations: 256,
                ..Default::default()
            },
        },
        ..Default::default()
    }
}

fn fixture(charge: i32, mult: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(2., 0.3, -0.2)).unwrap(),
        ],
        charge,
        mult,
    )
    .unwrap();
    let basis = BasisSet {
        name: "original valence KS test".into(),
        shells: vec![
            Shell::new(0, vec![0.7], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.2], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.8], &[1.], mol.atoms[1].position, 1).unwrap(),
        ],
    };
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 0.6, 0.03).unwrap()]).unwrap()],
    )
    .unwrap();
    (mol, basis, ecp)
}

struct Term<F> {
    name: &'static str,
    exchange: f64,
    calls: AtomicUsize,
    evaluate: F,
}
impl<F> Term<F> {
    fn new(exchange: f64, evaluate: F) -> Self {
        Self {
            name: "original-test-contribution",
            exchange,
            calls: AtomicUsize::new(0),
            evaluate,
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
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.exchange
    }
    fn evaluate(&self, ctx: &Ctx, p: &Density<'_>) -> Result<Evaluated> {
        (self.evaluate)(ctx, p)
    }
}
fn constant(ctx: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
    ctx.check_cancelled()?;
    Ok(Evaluated {
        energy: 0.,
        fock: None,
    })
}
fn nonlinear(_: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
    let (a, b) = match density {
        Density::Restricted(p) => {
            let half = p.axpy(-0.5, p)?;
            (half.clone(), half)
        }
        Density::Unrestricted { alpha, beta } => ((*alpha).clone(), (*beta).clone()),
    };
    // Original finite-dimensional functional: E_c=0.123+0.015*sum_sigma||P_sigma||².
    // The constant detects replacing E_c by an incorrect half-potential trace.
    let energy = 0.123
        + 0.015
            * a.as_slice()
                .iter()
                .chain(b.as_slice())
                .map(|x| x * x)
                .sum::<f64>();
    Ok(Evaluated {
        energy,
        fock: Some(Contribution::Unrestricted {
            alpha: a.axpy(-0.97, &a)?,
            beta: b.axpy(-0.97, &b)?,
        }),
    })
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} != {b}, tol={tol}");
}

fn reconstruct(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, state: &ks::KohnSham<'_>) {
    let one = |op| {
        MdEngine
            .one_electron(ctx, mol, basis, op, Derivative::Value)
            .unwrap()
    };
    let s = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1., &state.model().hamiltonian.attraction)
        .unwrap();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    let n = basis.n_functions();
    let channels = [state.alpha(), state.beta()];
    let mut energy = state.energy_ion() + 0.123;
    for ch in channels {
        let p = &ch.density;
        let mut f = h.clone();
        let mut count = 0.;
        for i in 0..n {
            for j in 0..n {
                count += p.get(i, j) * s.get(j, i);
                let mut g = 0.;
                for k in 0..n {
                    for l in 0..n {
                        g += (channels[0].density.get(k, l) + channels[1].density.get(k, l))
                            * eri[((i * n + j) * n + k) * n + l]
                            - state.contribution().exact_exchange
                                * p.get(k, l)
                                * eri[((i * n + k) * n + j) * n + l];
                    }
                }
                energy += p.get(i, j) * (h.get(i, j) + 0.5 * g) + 0.015 * p.get(i, j).powi(2);
                f.set(i, j, h.get(i, j) + g + 0.03 * p.get(i, j));
            }
        }
        close(
            count,
            f64::from(u32::try_from(ch.n_occupied).unwrap()),
            1e-9,
        );
        assert!(
            p.matmul(&s)
                .unwrap()
                .matmul(p)
                .unwrap()
                .axpy(-1., p)
                .unwrap()
                .max_abs()
                < 1e-9
        );
        let fc = f.matmul(&ch.coefficients).unwrap();
        let sc = s.matmul(&ch.coefficients).unwrap();
        for i in 0..n {
            for j in 0..ch.coefficients.cols() {
                close(fc.get(i, j), sc.get(i, j) * ch.orbital_energies[j], 1e-7);
            }
        }
    }
    close(energy, state.energy_total(), 1e-9);
    close(
        state.energy_total(),
        state.energy_electronic() + state.energy_ion(),
        1e-12,
    );
}

#[test]
fn nonlinear_closed_open_and_empty_beta_reconstruct_energy_and_focks() {
    let ctx = Ctx::new();
    for (charge, mult, spin) in [
        (0, 1, Spin::Restricted),
        (0, 1, Spin::Unrestricted),
        (-1, 2, Spin::Unrestricted),
        (1, 2, Spin::Unrestricted),
    ] {
        let (mol, basis, ecp) = fixture(charge, mult);
        let original = mol.clone();
        let term = Term::new(0.25, nonlinear);
        let state = ks::run(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &ecp,
            }],
            settings(),
            spin,
            &term,
        )
        .unwrap();
        reconstruct(&ctx, &mol, &basis, &state);
        assert_eq!(term.calls.load(Ordering::SeqCst), 1);
        assert_eq!(state.model().hamiltonian.removed_core_electrons, 10);
        assert_eq!(state.model().hamiltonian.effective_charges, [1, 1]);
        assert_eq!(mol, original);
        assert_eq!(
            state.occupation().total() + 10,
            mol.n_electrons().unwrap() as usize
        );
        assert!(!state.model().refinement.is_empty());
        assert!(
            state
                .budget()
                .terms
                .iter()
                .all(|t| t.basis == ConfidenceBasis::Heuristic)
        );
        assert!(
            state
                .budget()
                .omitted
                .iter()
                .any(|t| t == ks::UNCERTAINTY_OMISSION)
        );
        assert_eq!(ctx.memory().used(), 8 << 20);
        if charge == 1 {
            assert!(state.beta().density.as_slice().iter().all(|&v| v == 0.));
        }
        drop(state);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn zero_contribution_recovers_native_hf_bits_and_energy_only_is_added_once() {
    let ctx = Ctx::new();
    for (charge, mult, spin) in [
        (0, 1, Spin::Restricted),
        (-1, 2, Spin::Unrestricted),
        (1, 2, Spin::Unrestricted),
    ] {
        let (mol, basis, ecp) = fixture(charge, mult);
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let state = ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            spin,
            &Term::new(1., constant),
        )
        .unwrap();
        let expected = if spin == Spin::Restricted {
            extended::run_rhf(&ctx, &mol, &basis, &sites, settings().model)
                .unwrap()
                .result
                .scf
                .energy_total
        } else {
            let r = extended::run_uhf(&ctx, &mol, &basis, &sites, settings().model).unwrap();
            assert_eq!(
                state.alpha().density.as_slice(),
                r.result.alpha().density.as_slice()
            );
            assert_eq!(
                state.beta().density.as_slice(),
                r.result.beta().density.as_slice()
            );
            r.result.energy_total()
        };
        assert_eq!(state.energy_total().to_bits(), expected.to_bits());
        let shifted = Term::new(1., |_: &Ctx, _: &Density<'_>| {
            Ok(Evaluated {
                energy: 0.125,
                fock: None,
            })
        });
        let shifted = ks::run(&ctx, &mol, &basis, &sites, settings(), spin, &shifted).unwrap();
        close(shifted.energy_total() - state.energy_total(), 0.125, 1e-10);
    }
}

#[test]
fn paired_na_cl_and_mixed_nah_keep_physical_identity_and_valence_counts() {
    let ctx = Ctx::new();
    for (name, atoms, mult, spin) in [
        (
            "LANL2DZ",
            vec![Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap()],
            2,
            Spin::Unrestricted,
        ),
        (
            "LANL2DZ",
            vec![Atom::new("Cl", Point::bohr(0., 0., 0.)).unwrap()],
            2,
            Spin::Unrestricted,
        ),
        (
            "LANL2DZ+6-31G",
            vec![
                Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("H", Point::bohr(3.5, 0., 0.)).unwrap(),
            ],
            1,
            Spin::Restricted,
        ),
    ] {
        let mol = Molecule::new(atoms, 0, mult).unwrap();
        let pair = ecp_library::build(&ctx, name, &mol).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        let state = ks::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            settings(),
            spin,
            &Term::new(1., constant),
        )
        .unwrap();
        assert_eq!(state.occupation(), pair.occupation());
        assert_eq!(state.model().hamiltonian.removed_core_electrons, 10);
        assert_eq!(pair.molecule(), &mol);
        let expected = if spin == Spin::Restricted {
            extended::run_rhf(&ctx, &mol, pair.basis(), &sites, settings().model)
                .unwrap()
                .result
                .scf
                .energy_total
        } else {
            extended::run_uhf(&ctx, &mol, pair.basis(), &sites, settings().model)
                .unwrap()
                .result
                .energy_total()
        };
        assert_eq!(state.energy_total().to_bits(), expected.to_bits());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_occupied_admission_release_owners() {
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let plan = ks::work_plan(
        &Ctx::new(),
        &mol,
        &basis,
        &sites,
        settings(),
        Spin::Restricted,
    )
    .unwrap();
    assert_eq!(plan.contribution_bytes, 1 << 20);
    for short in [false, true] {
        let ctx = Ctx::new().with_memory_limit(plan.memory_bytes - u64::from(short));
        let result = ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Spin::Restricted,
            &Term::new(1., constant),
        );
        if short {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            let state = result.unwrap();
            assert_eq!(ctx.memory().used(), plan.result_bytes);
            drop(state);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(plan.memory_bytes);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Spin::Restricted,
            &Term::new(1., constant)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn retained_callback_quota_is_independent_of_solver_and_result() {
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let plan = ks::work_plan(
        &Ctx::new(),
        &mol,
        &basis,
        &sites,
        settings(),
        Spin::Restricted,
    )
    .unwrap();
    let ctx = Ctx::new().with_memory_limit(plan.memory_bytes);
    let saved = Mutex::new(None);
    let term = Term::new(1., |work: &Ctx, _: &Density<'_>| {
        *saved.lock().unwrap() = Some(work.clone());
        assert_eq!(work.memory().limit(), plan.contribution_bytes);
        Ok(Evaluated {
            energy: 0.,
            fock: None,
        })
    });
    let state = ks::run(
        &ctx,
        &mol,
        &basis,
        &sites,
        settings(),
        Spin::Restricted,
        &term,
    )
    .unwrap();
    assert_eq!(
        ctx.memory().used(),
        plan.result_bytes + plan.contribution_bytes
    );
    drop(state);
    assert_eq!(ctx.memory().used(), plan.contribution_bytes);
    drop(saved.lock().unwrap().take());
    assert_eq!(ctx.memory().used(), 0);
    let oversized = Term::new(1., |work: &Ctx, _: &Density<'_>| {
        let _reservation = work.reserve_memory(plan.contribution_bytes + 1)?;
        Ok(Evaluated {
            energy: 0.,
            fock: None,
        })
    });
    assert_eq!(
        ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Spin::Restricted,
            &oversized
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_callback_energy_shape_symmetry_and_spin_are_refused() {
    let (mol, basis, ecp) = fixture(0, 1);
    for mode in 0..5 {
        let ctx = Ctx::new();
        let term = Term::new(0.25, |_: &Ctx, _: &Density<'_>| {
            let n = if mode == 1 { 2 } else { 3 };
            let mut a = Matrix::zeros(n, n);
            let mut b = Matrix::zeros(n, n);
            if mode == 2 {
                a.set(0, 1, 1.);
            }
            if mode == 3 {
                b.set(0, 0, 1.);
            }
            if mode == 4 {
                a.set(0, 0, f64::NAN);
            }
            Ok(Evaluated {
                energy: if mode == 0 { f64::INFINITY } else { 0. },
                fock: Some(Contribution::Unrestricted { alpha: a, beta: b }),
            })
        });
        assert_eq!(
            ks::run(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &ecp
                }],
                settings(),
                Spin::Restricted,
                &term
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn metadata_domain_overflow_and_nonconvergence_refusals_release_owners() {
    let ctx = Ctx::new();
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for exchange in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert_eq!(
            ks::run(
                &ctx,
                &mol,
                &basis,
                &sites,
                settings(),
                Spin::Restricted,
                &Term::new(exchange, constant)
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    let mut blank = Term::new(1., constant);
    blank.name = " ";
    assert_eq!(
        ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Spin::Restricted,
            &blank
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let mut controls = settings();
    controls.contribution_workspace_bytes = u64::MAX;
    assert_eq!(
        ks::work_plan(&ctx, &mol, &basis, &sites, controls, Spin::Restricted)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    controls = settings();
    controls.model.scf.max_iterations = 1;
    assert_eq!(
        ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            controls,
            Spin::Restricted,
            &Term::new(0.25, nonlinear)
        )
        .unwrap_err()
        .code(),
        "SCF_NO_CONV"
    );
    let (open, basis, ecp) = fixture(1, 2);
    assert_eq!(
        ks::work_plan(
            &ctx,
            &open,
            &basis,
            &[Site {
                atom: 0,
                potential: &ecp
            }],
            settings(),
            Spin::Restricted
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn callback_and_stage_entry_exit_cancellation_return_no_state() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        ctx: Ctx,
        exit: bool,
        seen: AtomicUsize,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("scf/model/ks")
                && (matches!(p.detail, Detail::Enter) && !self.exit
                    || matches!(p.detail, Detail::Leave { .. }) && self.exit)
            {
                self.seen.fetch_add(1, Ordering::SeqCst);
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for exit in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Cancel {
            ctx: base.clone(),
            exit,
            seen: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        assert_eq!(
            ks::run(
                &ctx,
                &mol,
                &basis,
                &sites,
                settings(),
                Spin::Restricted,
                &Term::new(1., constant)
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(sink.seen.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let cancel = Term::new(1., |work: &Ctx, _: &Density<'_>| {
        work.cancel_token().cancel();
        Ok(Evaluated {
            energy: 0.,
            fock: None,
        })
    });
    assert_eq!(
        ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Spin::Restricted,
            &cancel
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn worker_counts_preserve_nonlinear_state_bits() {
    let mut expected = None;
    for workers in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let (mol, basis, ecp) = fixture(-1, 2);
                let state = ks::run(
                    &ctx,
                    &mol,
                    &basis,
                    &[Site {
                        atom: 0,
                        potential: &ecp,
                    }],
                    settings(),
                    Spin::Unrestricted,
                    &Term::new(0.25, nonlinear),
                )
                .unwrap();
                let mut bits = vec![
                    state.energy_total().to_bits(),
                    state.residual().to_bits(),
                    u64::from(state.iterations()),
                ];
                bits.extend(
                    state
                        .alpha()
                        .density
                        .as_slice()
                        .iter()
                        .chain(state.beta().density.as_slice())
                        .map(|v| v.to_bits()),
                );
                bits
            });
        if let Some(want) = &expected {
            assert_eq!(&bits, want);
        } else {
            expected = Some(bits);
        }
    }
}

#[test]
fn explicit_extra_callback_quota_is_funded_without_borrowing_solver_capacity() {
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let term = Term::new(1., |ctx: &Ctx, p: &Density<'_>| {
        let _storage = ctx.reserve_memory(2 << 20)?;
        constant(ctx, p)
    });
    let ctx = Ctx::new();
    assert_eq!(
        ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Spin::Restricted,
            &term
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let controls = Settings {
        contribution_workspace_bytes: 1 << 20,
        ..settings()
    };
    let plan = ks::work_plan(&ctx, &mol, &basis, &sites, controls, Spin::Restricted).unwrap();
    assert_eq!(plan.contribution_bytes, 2 << 20);
    let parent = Ctx::new().with_memory_limit(plan.memory_bytes);
    let observer = parent.clone();
    let funded = parent.reserve_memory(plan.memory_bytes).unwrap();
    drop(parent);
    let state = ks::run(
        &funded,
        &mol,
        &basis,
        &sites,
        controls,
        Spin::Restricted,
        &term,
    )
    .unwrap();
    assert_eq!(state.settings().contribution_workspace_bytes, 1 << 20);
    assert_eq!(funded.memory().used(), plan.result_bytes);
    assert_eq!(observer.memory().used(), plan.memory_bytes);
    drop(state);
    assert_eq!(funded.memory().used(), 0);
    drop(funded);
    assert_eq!(observer.memory().used(), 0);
}

#[test]
fn projected_rank_is_preserved_but_insufficient_retained_rank_is_refused() {
    let ctx = Ctx::new();
    let (mol, mut basis, ecp) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let term = Term::new(1., constant);
    let expected = ks::run(
        &ctx,
        &mol,
        &basis,
        &sites,
        settings(),
        Spin::Unrestricted,
        &term,
    )
    .unwrap()
    .energy_total();
    basis.shells.push(basis.shells[0].clone());
    let state = ks::run(
        &ctx,
        &mol,
        &basis,
        &sites,
        settings(),
        Spin::Unrestricted,
        &term,
    )
    .unwrap();
    assert_eq!(state.alpha().coefficients.rows(), 4);
    assert_eq!(state.alpha().coefficients.cols(), 3);
    close(state.energy_total(), expected, 1e-10);
    drop(state);
    let (mol, mut basis, ecp) = fixture(-1, 2);
    basis.shells = vec![basis.shells[0].clone(); 3];
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    // Structural occupation fits the offered AO count, not the retained rank.
    assert!(ks::work_plan(&ctx, &mol, &basis, &sites, settings(), Spin::Unrestricted).is_ok());
    assert!(
        ks::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Spin::Unrestricted,
            &term
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}
