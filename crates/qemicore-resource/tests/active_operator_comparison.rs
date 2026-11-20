//! Compare actual active Hamiltonians against independent full-sector spectra.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::ConfidenceBasis,
};
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space,
    transformed::comparison::{self as compare, Active, Source},
};
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

const ONE: Sector = Sector { alpha: 1, beta: 0 };
const FIRST: Space = Space { core: 0, active: 1 };
fn identity(n: usize) -> Matrix<f64> {
    let mut c = Matrix::square(n);
    for i in 0..n {
        c.set(i, i, 1.);
    }
    c
}
fn pair() -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![0., 2., 2., 3.]).unwrap()
}

#[test]
fn positive_and_negative_actual_scalar_shifts_require_both_sides() {
    let h = Matrix::square(1);
    let c = identity(1);
    for shift in [
        -1e200,
        -3.,
        -f64::from_bits(1),
        0.,
        f64::from_bits(1),
        2.,
        1e200,
    ] {
        let r = compare::run(
            &Ctx::new(),
            Source {
                one_body: &h,
                two_body: &[0.],
                coefficients: &c,
            },
            ONE,
            FIRST,
            &[1.],
            Active {
                one_body: &h,
                two_body: &[0.],
                scalar_ha: shift,
            },
        )
        .unwrap();
        assert_eq!(r.reference().loss_upper_ha().to_bits(), 0_f64.to_bits());
        assert_eq!(
            r.operator_mismatch_upper_ha().to_bits(),
            shift.abs().to_bits()
        );
        assert!(-r.minus_ha() <= -shift && -shift <= r.plus_ha());
        assert_eq!(r.active_scalar_ha().to_bits(), shift.to_bits());
        let term = r.term();
        assert_eq!(term.basis, ConfidenceBasis::Bound);
        assert_eq!(term.minus.to_bits(), r.minus_ha().to_bits());
        assert_eq!(term.plus.to_bits(), r.plus_ha().to_bits());
        assert!(
            term.source
                .unwrap()
                .contains("actual active lowest eigenvalue")
        );
        if shift == 0. {
            assert_eq!(r.minus_ha().to_bits(), 0_f64.to_bits());
            assert_eq!(r.plus_ha().to_bits(), 0_f64.to_bits());
        }
    }
}

#[test]
fn truncation_and_operator_mismatch_compose_outward() {
    let h = pair();
    let c = identity(2);
    let active = Matrix::square(1);
    for shift in [-3., 0.5] {
        let r = compare::run(
            &Ctx::new(),
            Source {
                one_body: &h,
                two_body: &[0.; 16],
                coefficients: &c,
            },
            ONE,
            FIRST,
            &[1.],
            Active {
                one_body: &active,
                two_body: &[0.],
                scalar_ha: shift,
            },
        )
        .unwrap();
        assert!(r.reference().loss_upper_ha() >= 1. && r.reference().loss_upper_ha() < 1. + 1e-12);
        assert!(r.operator_mismatch_upper_ha() >= shift.abs());
        assert!(r.minus_ha() >= 1. + shift.abs() && r.minus_ha() < 1. + shift.abs() + 1e-12);
        // Exact full ground=-1; actual active ground=shift.
        let correction = -1. - shift;
        assert!(-r.minus_ha() <= correction && correction <= r.plus_ha());
    }
}

#[test]
fn off_diagonal_actual_error_is_not_mistaken_for_zero_or_one_sided_loss() {
    let zero = Matrix::square(2);
    let c = identity(2);
    let actual = Matrix::from_col_major(2, 2, vec![0., 2., 2., 0.]).unwrap();
    let r = compare::run(
        &Ctx::new(),
        Source {
            one_body: &zero,
            two_body: &[0.; 16],
            coefficients: &c,
        },
        ONE,
        Space { core: 0, active: 3 },
        &[1., 0.],
        Active {
            one_body: &actual,
            two_body: &[0.; 16],
            scalar_ha: 0.,
        },
    )
    .unwrap();
    // Reference ground=0, actual ground=-2. Full selection still needs +2.
    assert_eq!(r.reference().loss_upper_ha().to_bits(), 0_f64.to_bits());
    assert!(r.plus_ha() >= 2. && r.plus_ha() < 2. + 1e-12);
    assert!(r.minus_ha() >= 2.);
}

#[test]
fn dense_transformed_reference_is_compared_to_actual_active_entries() {
    let mut h = Matrix::square(4);
    for i in 0..4 {
        h.set(i, i, 2. * i as f64 - 2.);
    }
    let c = Matrix::from_col_major(4, 2, vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5]).unwrap();
    let actual = Matrix::from_col_major(1, 1, vec![2.]).unwrap();
    let r = compare::run(
        &Ctx::new(),
        Source {
            one_body: &h,
            two_body: &[0.; 256],
            coefficients: &c,
        },
        ONE,
        FIRST,
        &[1.],
        Active {
            one_body: &actual,
            two_body: &[0.],
            scalar_ha: 0.,
        },
    )
    .unwrap();
    // Exact transformed h=[[1,-2],[-2,1]], ground=-1, selected=1, actual=2.
    assert!(r.reference().loss_upper_ha() >= 2. && r.reference().loss_upper_ha() < 2. + 1e-11);
    assert!(r.operator_mismatch_upper_ha() >= 1. && r.operator_mismatch_upper_ha() < 1. + 1e-11);
    assert!(r.minus_ha() >= 3. && r.minus_ha() < 3. + 1e-11);
}

fn fixture(n: usize) -> (Matrix<f64>, Vec<f64>) {
    let mut h = Matrix::square(n);
    let mut w = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            h.set(p, q, ((p + q) % 5) as f64 / 8. - 0.5);
            w.set(p, q, ((p + q) % 3) as f64 / 4. - 0.25);
        }
    }
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g[((p * n + q) * n + r) * n + s] = w.get(p, q) * w.get(r, s);
                }
            }
        }
    }
    (h, g)
}

// Independent orbital core-folding formula, rather than determinant projection.
fn folded(h: &Matrix<f64>, g: &[f64], space: Space) -> (Matrix<f64>, Vec<f64>, f64) {
    let n = h.rows();
    let at = |p, q, r, s| g[((p * n + q) * n + r) * n + s];
    let core: Vec<_> = (0..n).filter(|&i| space.core & (1 << i) != 0).collect();
    let active: Vec<_> = (0..n).filter(|&i| space.active & (1 << i) != 0).collect();
    let m = active.len();
    let mut one = Matrix::square(m);
    let mut two = vec![0.; m.pow(4)];
    let mut scalar = 0.;
    for &i in &core {
        scalar += 2. * h.get(i, i);
        for &j in &core {
            scalar += 2. * at(i, i, j, j) - at(i, j, j, i);
        }
    }
    for (p, &pp) in active.iter().enumerate() {
        for (q, &qq) in active.iter().enumerate() {
            let mut value = h.get(pp, qq);
            for &i in &core {
                value += 2. * at(pp, qq, i, i) - at(pp, i, i, qq);
            }
            one.set(p, q, value);
            for (r, &rr) in active.iter().enumerate() {
                for (s, &ss) in active.iter().enumerate() {
                    two[((p * m + q) * m + r) * m + s] = at(pp, qq, rr, ss);
                }
            }
        }
    }
    (one, two, scalar)
}
fn ground(h: &Matrix<f64>, g: &[f64], sector: Sector) -> f64 {
    let n = h.rows();
    let full = qemicore_ops::jordan_wigner::hamiltonian(h, g)
        .unwrap()
        .to_matrix()
        .unwrap();
    let states: Vec<_> = (0..1_usize << (2 * n))
        .filter(|&s| {
            (0..n).filter(|&p| s & (1 << (2 * p)) != 0).count() == sector.alpha
                && (0..n).filter(|&p| s & (2 << (2 * p)) != 0).count() == sector.beta
        })
        .collect();
    let mut matrix = Matrix::square(states.len());
    for (i, &p) in states.iter().enumerate() {
        for (j, &q) in states.iter().enumerate() {
            matrix.set(i, j, full.get(p, q));
        }
    }
    linalg::eigh(&Ctx::new(), &matrix).unwrap().0[0]
}

#[test]
fn noncontiguous_core_embeddings_and_independent_core_folding_agree() {
    let (h, g) = fixture(3);
    let c = identity(3);
    for (space, sector) in [
        (Space { core: 2, active: 5 }, Sector { alpha: 2, beta: 2 }),
        (Space { core: 4, active: 3 }, Sector { alpha: 2, beta: 1 }),
        (Space { core: 1, active: 4 }, Sector { alpha: 1, beta: 1 }),
    ] {
        let (mut ah, mut ag, scalar) = folded(&h, &g, space);
        let core = space.core.count_ones() as usize;
        let local = Sector {
            alpha: sector.alpha - core,
            beta: sector.beta - core,
        };
        let plan = compare::work_plan(3, 3, sector, space).unwrap();
        let trial = vec![1.; plan.selected_dimension];
        let efull = ground(&h, &g, sector);
        for changed in [false, true] {
            let scalar = if changed { scalar - 0.375 } else { scalar };
            if changed {
                ah.set(0, 0, ah.get(0, 0) + 0.25);
                ag[0] += 0.125;
            }
            let r = compare::run(
                &Ctx::new(),
                Source {
                    one_body: &h,
                    two_body: &g,
                    coefficients: &c,
                },
                sector,
                space,
                &trial,
                Active {
                    one_body: &ah,
                    two_body: &ag,
                    scalar_ha: scalar,
                },
            )
            .unwrap();
            if !changed {
                assert!(r.operator_mismatch_upper_ha() < 1e-10, "{r:?}");
            }
            let actual = ground(&ah, &ag, local) + scalar;
            assert!(
                -r.minus_ha() - 1e-12 <= efull - actual && efull - actual <= r.plus_ha() + 1e-12,
                "{r:?}"
            );
        }
    }
}

#[test]
fn empty_active_and_vacuum_compare_the_scalar_once() {
    let h = Matrix::from_col_major(1, 1, vec![-1.]).unwrap();
    let c = identity(1);
    let empty = Matrix::square(0);
    let r = compare::run(
        &Ctx::new(),
        Source {
            one_body: &h,
            two_body: &[0.5],
            coefficients: &c,
        },
        Sector { alpha: 1, beta: 1 },
        Space { core: 1, active: 0 },
        &[1.],
        Active {
            one_body: &empty,
            two_body: &[],
            scalar_ha: -1.5,
        },
    )
    .unwrap();
    assert_eq!(r.reference().loss_upper_ha().to_bits(), 0_f64.to_bits());
    assert!(r.operator_mismatch_upper_ha() < 1e-12);
    let v = compare::run(
        &Ctx::new(),
        Source {
            one_body: &empty,
            two_body: &[],
            coefficients: &empty,
        },
        Sector { alpha: 0, beta: 0 },
        Space { core: 0, active: 0 },
        &[1.],
        Active {
            one_body: &empty,
            two_body: &[],
            scalar_ha: -2.,
        },
    )
    .unwrap();
    assert!(v.plus_ha() >= 2. && v.plus_ha() < 2. + 1e-12);
}

#[test]
fn actual_shapes_symmetry_scalar_and_late_numeric_failure_refuse() {
    let h = pair();
    let c = identity(2);
    let active = Matrix::square(1);
    let ctx = Ctx::new();
    let source = Source {
        one_body: &h,
        two_body: &[0.; 16],
        coefficients: &c,
    };
    for scalar in [f64::NAN, f64::INFINITY] {
        assert!(
            compare::run(
                &ctx,
                source,
                ONE,
                FIRST,
                &[1.],
                Active {
                    one_body: &active,
                    two_body: &[0.],
                    scalar_ha: scalar
                }
            )
            .is_err()
        );
    }
    assert!(
        compare::run(
            &ctx,
            source,
            ONE,
            FIRST,
            &[1.],
            Active {
                one_body: &c,
                two_body: &[0.; 16],
                scalar_ha: 0.
            }
        )
        .is_err()
    );
    assert!(
        compare::run(
            &ctx,
            source,
            ONE,
            FIRST,
            &[1.],
            Active {
                one_body: &active,
                two_body: &[],
                scalar_ha: 0.
            }
        )
        .is_err()
    );
    let bad = Matrix::from_col_major(2, 2, vec![0., 1., 1_f64.next_up(), 0.]).unwrap();
    assert!(
        compare::run(
            &ctx,
            source,
            ONE,
            Space { core: 0, active: 3 },
            &[1., 0.],
            Active {
                one_body: &bad,
                two_body: &[0.; 16],
                scalar_ha: 0.
            }
        )
        .is_err()
    );
    let huge = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
    assert_eq!(
        compare::run(
            &ctx,
            source,
            ONE,
            FIRST,
            &[1.],
            Active {
                one_body: &huge,
                two_body: &[0.],
                scalar_ha: 0.
            }
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn complete_peak_and_all_cancellation_stages_release_both_operators() {
    let h = pair();
    let c = identity(2);
    let active = Matrix::square(1);
    let source = Source {
        one_body: &h,
        two_body: &[0.; 16],
        coefficients: &c,
    };
    let actual = Active {
        one_body: &active,
        two_body: &[0.],
        scalar_ha: 0.,
    };
    let bytes = compare::work_plan(2, 2, ONE, FIRST).unwrap().bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(compare::run(&ctx, source, ONE, FIRST, &[1.], actual).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    for occupied in [true, false] {
        let ctx = Ctx::new().with_memory_limit(bytes - u64::from(!occupied));
        let owner = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            compare::run(&ctx, source, ONE, FIRST, &[1.], actual)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
    for stage in [
        "entry",
        "determinant_bound_validate",
        "orbital_bound_one_body",
        "orbital_bound_two_body",
        "orbital_bound_symmetry",
        "determinant_bound_states",
        "determinant_bound_assembly",
        "active_subspace_validate",
        "active_subspace_rayleigh",
        "active_subspace_complement",
        "active_subspace_publish",
        "active_operator_compare",
        "active_operator_difference",
        "determinant_bound_publish",
        "active_operator_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            compare::run(&live, source, ONE, FIRST, &[1.], actual)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn fingerprint(e: compare::Evidence) -> String {
    let r = e.reference();
    qemicore_common::hash::content_hash(
        &(
            (
                r.ao_functions(),
                r.orbitals(),
                r.dimensions(),
                r.sector().alpha,
                r.sector().beta,
                r.space().core,
                r.space().active,
            ),
            (
                r.loss_upper_ha().to_bits(),
                r.trial_energy_upper_ha().to_bits(),
                r.complement_lower_ha().map(f64::to_bits),
                r.coupling_norm_upper_ha().to_bits(),
            ),
            (
                e.operator_mismatch_upper_ha().to_bits(),
                e.minus_ha().to_bits(),
                e.plus_ha().to_bits(),
                e.active_scalar_ha().to_bits(),
            ),
        ),
        "active-operator-comparison-evidence/1",
    )
    .unwrap()
    .to_hex()
}
#[test]
fn all_evidence_bits_match_with_one_two_and_eight_workers() {
    let calculate = || {
        let h = pair();
        let c = identity(2);
        let a = Matrix::square(1);
        compare::run(
            &Ctx::new(),
            Source {
                one_body: &h,
                two_body: &[0.; 16],
                coefficients: &c,
            },
            ONE,
            FIRST,
            &[1.],
            Active {
                one_body: &a,
                two_body: &[0.],
                scalar_ha: -0.5,
            },
        )
        .unwrap()
    };
    let expected = calculate();
    for workers in [1, 2, 8] {
        let threads: Vec<_> = (0..workers)
            .map(|_| std::thread::spawn(calculate))
            .collect();
        for thread in threads {
            let r = thread.join().unwrap();
            assert_eq!(r, expected);
            assert_eq!(fingerprint(r), fingerprint(expected));
        }
    }
    eprintln!(
        "active operator comparison witness: {}",
        fingerprint(expected)
    );
}
