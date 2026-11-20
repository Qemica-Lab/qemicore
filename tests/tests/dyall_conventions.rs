//! Independent Dyall convention prototype compared with the native operator.
//!
//! Original algebra in Qemicore's real chemists' convention. Scientific source:
//! Kollmar, Sivalingam, Guo and Neese, JCP 155, 234104 (2021), §II Eqs. 3–8,
//! doi:10.1063/5.0072129 (article CC-BY-4.0, except noted material). The source
//! and licence were reviewed, and the index translation is independent.
//! No article text, implementation, optimized contraction scheme or data is copied.

use qemicore_common::ctx::Ctx;
use qemicore_corr::{
    active::{self, ActiveHamiltonian, ActiveSpace},
    casci::{self, Reference, Sector},
    dyall,
};
use qemicore_ops::jordan_wigner;
use qemicore_tensor::dense::Matrix;

struct Trial {
    cas: ActiveHamiltonian,
    reference: Reference,
    fock: Matrix<f64>,
    full_density: Matrix<f64>,
    dyall: ActiveHamiltonian,
    embedded: Vec<usize>,
}

fn integral(h: &ActiveHamiltonian, p: usize, q: usize, r: usize, s: usize) -> f64 {
    let n = h.one_body.rows();
    h.two_body[((p * n + q) * n + r) * n + s]
}

fn model() -> ActiveHamiltonian {
    let n = 4;
    let mut h = ActiveHamiltonian {
        one_body: Matrix::square(n),
        two_body: vec![0.0; n.pow(4)],
        core_energy: 0.731,
    };
    let factor =
        |p: usize, q: usize| 0.08 * f64::from(u32::try_from(p.min(q) * n + p.max(q) + 1).unwrap());
    for p in 0..n {
        for q in 0..n {
            let value = if p == q {
                [-1.2, -1.0, -0.3, 0.1][p]
            } else {
                0.025 * f64::from(u32::try_from(p + q + 1).unwrap())
            };
            h.one_body.set(p, q, value);
            for r in 0..n {
                for s in 0..n {
                    h.two_body[((p * n + q) * n + r) * n + s] = factor(p, q) * factor(r, s);
                }
            }
        }
    }
    h
}

fn embed(state: u64, space: &ActiveSpace) -> usize {
    // Inserting closed-shell core pairs crosses an even number of fermion
    // operators; ascending active orbitals therefore retain their CI phases.
    let mut full = space
        .core
        .iter()
        .fold(0_u64, |bits, &i| bits | (3 << (2 * i)));
    for (slot, &orbital) in space.active.iter().enumerate() {
        for spin in 0..2 {
            if state & (1 << (2 * slot + spin)) != 0 {
                full |= 1 << (2 * orbital + spin);
            }
        }
    }
    usize::try_from(full).unwrap()
}

fn trial(ctx: &Ctx, h: &ActiveHamiltonian, space: &ActiveSpace) -> Trial {
    let n = h.one_body.rows();
    assert!(space.core.windows(2).all(|w| w[0] < w[1]));
    assert!(space.active.windows(2).all(|w| w[0] < w[1]));
    assert!(space.core.iter().all(|i| !space.active.contains(i)));
    let mut cas =
        active::hamiltonian(ctx, &h.one_body, &h.two_body, &Matrix::identity(n), space).unwrap();
    cas.core_energy += h.core_energy;
    let sector = Sector {
        alpha: space.electrons / 2,
        beta: space.electrons / 2,
    };
    let reference = casci::run(ctx, &cas, sector).unwrap();
    let density = casci::one_particle_density(ctx, space.active.len(), sector, &reference).unwrap();
    let gamma = density.alpha.axpy(1.0, &density.beta).unwrap();
    let mut full_density = Matrix::square(n);
    for &i in &space.core {
        full_density.set(i, i, 2.0);
    }
    for (t, &p) in space.active.iter().enumerate() {
        for (u, &q) in space.active.iter().enumerate() {
            full_density.set(p, q, gamma.get(t, u));
        }
    }
    let mut fock = h.one_body.clone();
    for p in 0..n {
        for q in 0..n {
            let mut value = h.one_body.get(p, q);
            for &i in &space.core {
                value += 2.0 * integral(h, p, q, i, i) - integral(h, p, i, i, q);
            }
            for (t, &a) in space.active.iter().enumerate() {
                for (u, &b) in space.active.iter().enumerate() {
                    value +=
                        gamma.get(t, u) * (integral(h, p, q, a, b) - 0.5 * integral(h, p, a, b, q));
                }
            }
            fock.set(p, q, value);
        }
    }
    let mut dyall = ActiveHamiltonian {
        one_body: Matrix::square(n),
        two_body: vec![0.0; n.pow(4)],
        core_energy: cas.core_energy,
    };
    for &i in &space.core {
        dyall.core_energy -= 2.0 * fock.get(i, i);
    }
    let external: Vec<_> = (0..n)
        .filter(|i| !space.core.contains(i) && !space.active.contains(i))
        .collect();
    for block in [&space.core, &external] {
        for &p in block {
            for &q in block {
                dyall.one_body.set(p, q, fock.get(p, q));
            }
        }
    }
    for (t, &p) in space.active.iter().enumerate() {
        for (u, &q) in space.active.iter().enumerate() {
            dyall.one_body.set(p, q, cas.one_body.get(t, u));
            for &r in &space.active {
                for &s in &space.active {
                    dyall.two_body[((p * n + q) * n + r) * n + s] = integral(h, p, q, r, s);
                }
            }
        }
    }
    let embedded = reference
        .determinants
        .iter()
        .map(|&state| embed(state, space))
        .collect();
    let result = Trial {
        cas,
        reference,
        fock,
        full_density,
        dyall,
        embedded,
    };
    check_native(ctx, h, space, &result);
    result
}

fn expanded(operator: &dyall::Operator) -> ActiveHamiltonian {
    let n = operator.one_body().rows();
    let space = operator.space();
    let mut out = ActiveHamiltonian {
        one_body: operator.one_body().clone(),
        two_body: vec![0.0; n.pow(4)],
        core_energy: operator.constant(),
    };
    for (p, &a) in space.active.iter().enumerate() {
        for (q, &b) in space.active.iter().enumerate() {
            for (r, &c) in space.active.iter().enumerate() {
                for (s, &d) in space.active.iter().enumerate() {
                    out.two_body[((a * n + b) * n + c) * n + d] =
                        integral(operator.active_hamiltonian(), p, q, r, s);
                }
            }
        }
    }
    out
}

fn check_native(ctx: &Ctx, h: &ActiveHamiltonian, space: &ActiveSpace, expected: &Trial) {
    let sector = Sector {
        alpha: space.electrons / 2,
        beta: space.electrons / 2,
    };
    let result = dyall::run(ctx, h, space, sector).unwrap();
    assert_eq!(result.space(), space);
    assert_eq!(result.sector(), sector);
    assert!((result.reference().energy - expected.reference.energy).abs() < 1e-11);
    assert!(
        result
            .generalized_fock()
            .axpy(-1.0, &expected.fock)
            .unwrap()
            .norm()
            < 1e-11
    );
    assert!(
        matrix(&expanded(&result))
            .axpy(-1.0, &matrix(&expected.dyall))
            .unwrap()
            .norm()
            < 1e-10
    );
    let gamma = result
        .density()
        .alpha
        .axpy(1.0, &result.density().beta)
        .unwrap();
    for (p, &a) in space.active.iter().enumerate() {
        for (q, &b) in space.active.iter().enumerate() {
            assert!((gamma.get(p, q) - expected.full_density.get(a, b)).abs() < 1e-12);
        }
    }
}

#[test]
fn native_odd_spin_sectors_preserve_cas_action_and_spin_flip_fock() {
    let ctx = Ctx::new();
    let h = model();
    let space = ActiveSpace {
        core: vec![1],
        active: vec![0, 2],
        electrons: 3,
    };
    let a = dyall::run(&ctx, &h, &space, Sector { alpha: 2, beta: 1 }).unwrap();
    let b = dyall::run(&ctx, &h, &space, Sector { alpha: 1, beta: 2 }).unwrap();
    assert!((a.reference().energy - b.reference().energy).abs() < 1e-11);
    assert!(
        a.generalized_fock()
            .axpy(-1.0, b.generalized_fock())
            .unwrap()
            .norm()
            < 1e-11
    );
    let result = Trial {
        cas: a.active_hamiltonian().clone(),
        reference: a.reference().clone(),
        fock: a.generalized_fock().clone(),
        full_density: Matrix::square(4),
        dyall: expanded(&a),
        embedded: a
            .reference()
            .determinants
            .iter()
            .map(|&d| embed(d, &space))
            .collect(),
    };
    check_restriction_and_action(&h, &result);
}

#[test]
fn native_partition_shape_and_finite_arithmetic_refusals() {
    let ctx = Ctx::new();
    let h = model();
    let space = ActiveSpace {
        core: vec![1],
        active: vec![0, 2],
        electrons: 2,
    };
    let sector = Sector { alpha: 1, beta: 1 };
    for bad in [
        ActiveSpace {
            core: vec![1, 1],
            ..space.clone()
        },
        ActiveSpace {
            core: vec![2, 1],
            ..space.clone()
        },
        ActiveSpace {
            core: vec![0],
            ..space.clone()
        },
        ActiveSpace {
            active: vec![2, 0],
            ..space.clone()
        },
        ActiveSpace {
            active: vec![0, 0],
            ..space.clone()
        },
        ActiveSpace {
            active: vec![0, 4],
            ..space.clone()
        },
        ActiveSpace {
            electrons: 3,
            ..space.clone()
        },
    ] {
        assert_eq!(
            dyall::run(&ctx, &h, &bad, sector).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for bad_sector in [
        Sector { alpha: 3, beta: 0 },
        Sector {
            alpha: usize::MAX,
            beta: 1,
        },
    ] {
        assert!(dyall::workspace_bytes(4, &space, bad_sector).is_err());
    }
    assert!(dyall::workspace_bytes(33, &space, sector).is_err());
    let huge = ActiveSpace {
        core: vec![],
        active: (0..16).collect(),
        electrons: 16,
    };
    assert!(dyall::workspace_bytes(16, &huge, Sector { alpha: 8, beta: 8 }).is_err());
    let mut bad = h.clone();
    bad.two_body.pop();
    assert_eq!(
        dyall::run(&ctx, &bad, &space, sector).unwrap_err().code(),
        "INVALID_INPUT"
    );
    bad = h.clone();
    bad.one_body.set(0, 1, f64::NAN);
    assert_eq!(
        dyall::run(&ctx, &bad, &space, sector).unwrap_err().code(),
        "INVALID_INPUT"
    );
    bad = h.clone();
    bad.one_body.set(0, 1, 42.0);
    assert_eq!(
        dyall::run(&ctx, &bad, &space, sector).unwrap_err().code(),
        "INVALID_INPUT"
    );
    bad = h;
    bad.one_body.set(1, 1, f64::MAX);
    assert_eq!(
        dyall::run(&ctx, &bad, &space, sector).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_exact_short_held_memory_cancellation_and_vacuum() {
    use qemicore_tensor::workspace::Reservation;
    let h = model();
    let space = ActiveSpace {
        core: vec![1],
        active: vec![0, 2],
        electrons: 2,
    };
    let sector = Sector { alpha: 1, beta: 1 };
    let bytes = dyall::workspace_bytes(4, &space, sector).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    dyall::run(&ctx, &h, &space, sector).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        dyall::run(&short, &h, &space, sector).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(
        dyall::run(&ctx, &h, &space, sector).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(
        dyall::run(&ctx, &h, &space, sector).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let vacuum = ActiveHamiltonian {
        one_body: Matrix::square(0),
        two_body: vec![],
        core_energy: 1.25,
    };
    let space = ActiveSpace {
        core: vec![],
        active: vec![],
        electrons: 0,
    };
    let result = dyall::run(&Ctx::new(), &vacuum, &space, Sector { alpha: 0, beta: 0 }).unwrap();
    assert_eq!(result.constant().to_bits(), 1.25_f64.to_bits());
    assert_eq!(result.reference().energy.to_bits(), 1.25_f64.to_bits());
}

#[test]
fn native_worker_counts_preserve_operator_bits() {
    let h = model();
    let space = ActiveSpace {
        core: vec![1],
        active: vec![0, 2],
        electrons: 2,
    };
    let bits = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let op = dyall::run(&Ctx::new(), &h, &space, Sector { alpha: 1, beta: 1 }).unwrap();
                op.one_body()
                    .as_slice()
                    .iter()
                    .chain(op.generalized_fock().as_slice())
                    .chain(op.reference().coefficients.iter())
                    .copied()
                    .chain([op.constant(), op.reference().energy])
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            })
    };
    assert_eq!(bits(1), bits(2));
    assert_eq!(bits(1), bits(8));
}

#[test]
fn native_inactive_and_external_offdiagonal_blocks_match_the_oracle() {
    let ctx = Ctx::new();
    let h = model();
    for space in [
        ActiveSpace {
            core: vec![0],
            active: vec![1],
            electrons: 2,
        },
        ActiveSpace {
            core: vec![0, 2],
            active: vec![1],
            electrons: 2,
        },
        ActiveSpace {
            core: vec![],
            active: vec![1],
            electrons: 0,
        },
    ] {
        let result = trial(&ctx, &h, &space);
        check_restriction_and_action(&h, &result);
    }
}

#[test]
fn native_full_space_boundary_retains_high_orbital_indices() {
    let mut h = ActiveHamiltonian {
        one_body: Matrix::square(32),
        two_body: vec![0.0; 32_usize.pow(4)],
        core_energy: 0.25,
    };
    h.one_body.set(30, 30, -2.0);
    h.one_body.set(31, 31, -0.5);
    let space = ActiveSpace {
        core: vec![30],
        active: vec![31],
        electrons: 1,
    };
    let sector = Sector { alpha: 1, beta: 0 };
    let ctx = Ctx::new().with_memory_limit(dyall::workspace_bytes(32, &space, sector).unwrap());
    let result = dyall::run(&ctx, &h, &space, sector).unwrap();
    assert_eq!(result.reference().energy.to_bits(), (-4.25_f64).to_bits());
    assert_eq!(result.constant().to_bits(), 0.25_f64.to_bits());
    assert_eq!(
        result.one_body().get(31, 31).to_bits(),
        (-0.5_f64).to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_publication_does_not_advertise_a_perturbation_energy_or_budget() {
    let document = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let methods: Vec<_> = document["methods"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["module"] == "qemicore_corr::dyall")
        .collect();
    assert_eq!(methods.len(), 1);
    assert_eq!(methods[0]["entry_points"], serde_json::json!(["run()"]));
    assert!(methods[0]["budget_terms"].as_array().unwrap().is_empty());
    let limits = methods[0]["validity"]["limitations"].as_array().unwrap();
    assert!(
        limits
            .iter()
            .any(|v| v.as_str().unwrap().contains("Rust API only"))
    );
    assert!(limits.iter().any(|v| {
        v.as_str()
            .unwrap()
            .contains("not a new JobSpec method, NEVPT2 energy")
    }));
    let citations = qemicore_common::provenance::citation::for_module("qemicore_corr::dyall");
    assert_eq!(citations.len(), 2);
    assert!(citations.iter().any(|c| c.key == "kollmar2021nevpt"));
    assert!(citations.iter().any(|c| c.key == "guo2016nevpt"));
}

fn matrix(h: &ActiveHamiltonian) -> Matrix<f64> {
    let mut result = jordan_wigner::hamiltonian(&h.one_body, &h.two_body)
        .unwrap()
        .to_matrix()
        .unwrap();
    for row in 0..result.rows() {
        result.set(row, row, result.get(row, row) + h.core_energy);
    }
    result
}

fn check_restriction_and_action(h: &ActiveHamiltonian, trial: &Trial) {
    let full = matrix(h);
    let dyall = matrix(&trial.dyall);
    let cas = matrix(&trial.cas);
    for (a, &row) in trial.embedded.iter().enumerate() {
        for (b, &col) in trial.embedded.iter().enumerate() {
            let small_row = usize::try_from(trial.reference.determinants[a]).unwrap();
            let small_col = usize::try_from(trial.reference.determinants[b]).unwrap();
            assert!((full.get(row, col) - cas.get(small_row, small_col)).abs() < 1e-11);
            assert!((dyall.get(row, col) - full.get(row, col)).abs() < 1e-11);
        }
    }
    for row in 0..dyall.rows() {
        let applied: f64 = trial
            .embedded
            .iter()
            .zip(&trial.reference.coefficients)
            .map(|(&col, &c)| dyall.get(row, col) * c)
            .sum();
        let coefficient = trial
            .embedded
            .iter()
            .position(|&i| i == row)
            .map_or(0.0, |i| trial.reference.coefficients[i]);
        assert!((applied - trial.reference.energy * coefficient).abs() < 1e-10);
    }
}

#[test]
fn noncontiguous_closed_core_preserves_the_whole_cas_operator_and_reference() {
    let ctx = Ctx::new();
    let h = model();
    let space = ActiveSpace {
        core: vec![1],
        active: vec![0, 2],
        electrons: 2,
    };
    let baseline = trial(&ctx, &h, &space);
    assert_eq!(baseline.embedded, [15, 30, 45, 60]);
    check_restriction_and_action(&h, &baseline);
    let mut shifted = h.clone();
    shifted.core_energy += 2.75;
    let other = trial(&ctx, &shifted, &space);
    check_restriction_and_action(&shifted, &other);
    assert!((other.reference.energy - baseline.reference.energy - 2.75).abs() < 1e-12);
    let delta = matrix(&other.dyall)
        .axpy(-1.0, &matrix(&baseline.dyall))
        .unwrap();
    for p in 0..delta.rows() {
        for q in 0..delta.cols() {
            assert!((delta.get(p, q) - if p == q { 2.75 } else { 0.0 }).abs() < 1e-12);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn empty_and_full_active_spaces_have_the_correct_operator_limits() {
    let ctx = Ctx::new();
    let h = model();
    let empty = ActiveSpace {
        core: vec![0, 1],
        active: vec![],
        electrons: 0,
    };
    check_restriction_and_action(&h, &trial(&ctx, &h, &empty));
    let all = ActiveSpace {
        core: vec![],
        active: vec![0, 1, 2, 3],
        electrons: 4,
    };
    let result = trial(&ctx, &h, &all);
    check_restriction_and_action(&h, &result);
    assert!(
        matrix(&result.dyall)
            .axpy(-1.0, &matrix(&h))
            .unwrap()
            .norm()
            < 1e-11
    );
    assert_eq!(ctx.memory().used(), 0);
}

fn mean_field_energy(h: &ActiveHamiltonian, density: &Matrix<f64>) -> f64 {
    let n = density.rows();
    let mut energy = h.core_energy;
    for p in 0..n {
        for q in 0..n {
            energy += density.get(p, q) * h.one_body.get(q, p);
            for r in 0..n {
                for s in 0..n {
                    energy += (0.5 * density.get(p, q) * density.get(r, s)
                        - 0.25 * density.get(p, r) * density.get(q, s))
                        * integral(h, p, q, r, s);
                }
            }
        }
    }
    energy
}

#[test]
fn generalized_fock_matches_independent_density_functional_derivatives() {
    let ctx = Ctx::new();
    let h = model();
    let space = ActiveSpace {
        core: vec![1],
        active: vec![0, 2],
        electrons: 2,
    };
    let result = trial(&ctx, &h, &space);
    assert!(
        result.full_density.get(0, 2).abs() > 1e-6,
        "probe must differ from canonical HF occupations"
    );
    // This derivative is of the spin-averaged mean-field density functional,
    // not a claim that the correlated energy is given by that functional.
    let step = 1e-4;
    for p in 0..4 {
        for q in 0..=p {
            let mut plus = result.full_density.clone();
            let mut minus = result.full_density.clone();
            plus.set(p, q, result.full_density.get(p, q) + step);
            plus.set(q, p, result.full_density.get(q, p) + step);
            minus.set(p, q, result.full_density.get(p, q) - step);
            minus.set(q, p, result.full_density.get(q, p) - step);
            let derivative =
                (mean_field_energy(&h, &plus) - mean_field_energy(&h, &minus)) / (2.0 * step);
            let expected = result.fock.get(p, q) * if p == q { 1.0 } else { 2.0 };
            assert!(
                (derivative - expected).abs() < 1e-9,
                "{p}/{q}: {derivative} != {expected}"
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}
