//! Explicit operator construction, independently checked before comparison.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space,
    transformed::{
        comparison::{self, Active, Source},
        projection,
    },
};
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

fn fixture() -> (Matrix<f64>, Vec<f64>, Matrix<f64>) {
    let mut h = Matrix::square(3);
    let mut g = vec![0.; 81];
    for p in 0..3 {
        for q in 0..3 {
            h.set(p, q, (p + q) as f64 / 4. - 1.);
            for r in 0..3 {
                for s in 0..3 {
                    g[((p * 3 + q) * 3 + r) * 3 + s] =
                        (p + q + 1) as f64 * (r + s + 1) as f64 / 64.;
                }
            }
        }
    }
    (
        h,
        g,
        Matrix::from_col_major(3, 3, vec![1., 0.5, 0., -0.5, 1., 0.5, 0.5, 0., 1.]).unwrap(),
    )
}
fn source<'a>(h: &'a Matrix<f64>, g: &'a [f64], c: &'a Matrix<f64>) -> Source<'a> {
    Source {
        one_body: h,
        two_body: g,
        coefficients: c,
    }
}
fn direct(h: &Matrix<f64>, g: &[f64], c: &Matrix<f64>) -> (Matrix<f64>, Vec<f64>) {
    let (a, n) = (c.rows(), c.cols());
    let mut one = Matrix::square(n);
    let mut two = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            let mut v = 0.;
            for i in 0..a {
                for j in 0..a {
                    v += c.get(i, p) * h.get(i, j) * c.get(j, q);
                }
            }
            one.set(p, q, v);
            for r in 0..n {
                for s in 0..n {
                    let mut v = 0.;
                    for i in 0..a {
                        for j in 0..a {
                            for k in 0..a {
                                for l in 0..a {
                                    v += c.get(i, p)
                                        * c.get(j, q)
                                        * c.get(k, r)
                                        * c.get(l, s)
                                        * g[((i * a + j) * a + k) * a + l];
                                }
                            }
                        }
                    }
                    two[((p * n + q) * n + r) * n + s] = v;
                }
            }
        }
    }
    (one, two)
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
fn symmetric(p: &projection::Hamiltonian) {
    let n = p.one_body.rows();
    let at = |i: usize, j: usize, k: usize, l: usize| {
        p.two_body[((i * n + j) * n + k) * n + l].to_bits()
    };
    for i in 0..n {
        for j in 0..n {
            assert_eq!(
                p.one_body.get(i, j).to_bits(),
                p.one_body.get(j, i).to_bits()
            );
            for k in 0..n {
                for l in 0..n {
                    assert_eq!(at(i, j, k, l), at(j, i, k, l));
                    assert_eq!(at(i, j, k, l), at(i, j, l, k));
                    assert_eq!(at(i, j, k, l), at(k, l, i, j));
                }
            }
        }
    }
}

#[test]
fn dyadic_transform_and_noncontiguous_core_folding_match_independent_formulas() {
    let (h, g, c) = fixture();
    let (one, two) = direct(&h, &g, &c);
    let at = |p, q, r, s| two[((p * 3 + q) * 3 + r) * 3 + s];
    for core in 0..3 {
        let active: Vec<_> = (0..3).filter(|&i| i != core).collect();
        let p = projection::run(
            &Ctx::new(),
            source(&h, &g, &c),
            Space {
                core: 1 << core,
                active: 7 ^ (1 << core),
            },
        )
        .unwrap();
        symmetric(&p);
        assert!(
            (p.core_energy - (2. * one.get(core, core) + at(core, core, core, core))).abs() < 1e-12
        );
        for (i, &a) in active.iter().enumerate() {
            for (j, &b) in active.iter().enumerate() {
                let expected = one.get(a, b) + 2. * at(a, b, core, core) - at(a, core, core, b);
                assert!((p.one_body.get(i, j) - expected).abs() < 1e-12);
                for (k, &d) in active.iter().enumerate() {
                    for (l, &e) in active.iter().enumerate() {
                        assert!(
                            (p.two_body[((i * 2 + j) * 2 + k) * 2 + l] - at(a, b, d, e)).abs()
                                < 1e-12
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn constructed_operator_comparison_contains_independent_open_shell_spectra() {
    let (h, g, c) = fixture();
    let (one, two) = direct(&h, &g, &c);
    let sector = Sector { alpha: 2, beta: 1 };
    let space = Space { core: 2, active: 5 };
    let ctx = Ctx::new();
    let p = projection::run(&ctx, source(&h, &g, &c), space).unwrap();
    let bound = comparison::run(
        &ctx,
        source(&h, &g, &c),
        sector,
        space,
        &[1., 0.],
        Active {
            one_body: &p.one_body,
            two_body: &p.two_body,
            scalar_ha: p.core_energy,
        },
    )
    .unwrap();
    let delta = ground(&one, &two, sector)
        - ground(&p.one_body, &p.two_body, Sector { alpha: 1, beta: 0 })
        - p.core_energy;
    assert!(delta >= -bound.minus_ha() - 1e-12 && delta <= bound.plus_ha() + 1e-12);
    assert!(bound.operator_mismatch_upper_ha() < 1e-10);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn full_empty_and_rectangular_spaces_keep_exact_symmetry() {
    let (h, g, c) = fixture();
    for space in [
        Space { core: 0, active: 7 },
        Space { core: 7, active: 0 },
        Space { core: 0, active: 0 },
    ] {
        let p = projection::run(&Ctx::new(), source(&h, &g, &c), space).unwrap();
        symmetric(&p);
        assert_eq!(p.one_body.rows(), space.active.count_ones() as usize);
        assert!(p.core_energy.is_finite());
    }
    let c = Matrix::from_col_major(3, 2, vec![1., 0.5, 0., -0.5, 1., 0.5]).unwrap();
    symmetric(
        &projection::run(
            &Ctx::new(),
            source(&h, &g, &c),
            Space { core: 0, active: 3 },
        )
        .unwrap(),
    );
    let zero = Matrix::square(0);
    let p = projection::run(
        &Ctx::new(),
        source(&zero, &[], &zero),
        Space { core: 0, active: 0 },
    )
    .unwrap();
    assert!(p.two_body.is_empty());
    assert_eq!(p.core_energy.to_bits(), 0_f64.to_bits());
}

#[test]
fn asymmetry_shapes_nonfinite_and_endpoint_overflow_refuse_without_repair() {
    let (h, g, c) = fixture();
    let space = Space { core: 2, active: 5 };
    let ctx = Ctx::new();
    let mut bad = h.clone();
    bad.set(0, 1, bad.get(0, 1).next_up());
    assert!(projection::run(&ctx, source(&bad, &g, &c), space).is_err());
    let mut badg = g.clone();
    badg[1] = badg[1].next_up();
    assert!(projection::run(&ctx, source(&h, &badg, &c), space).is_err());
    assert!(projection::run(&ctx, source(&h, &g[..80], &c), space).is_err());
    let mut badc = c.clone();
    badc.set(0, 0, f64::NAN);
    assert!(projection::run(&ctx, source(&h, &g, &badc), space).is_err());
    assert!(projection::workspace_bytes(33, 3, space).is_err());
    assert!(projection::workspace_bytes(8, 9, space).is_err());
    assert!(projection::workspace_bytes(3, 3, Space { core: 2, active: 3 }).is_err());
    let huge = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
    let one = Matrix::from_col_major(1, 1, vec![1.]).unwrap();
    assert_eq!(
        projection::run(
            &ctx,
            source(&huge, &[0.], &one),
            Space { core: 0, active: 1 }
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
fn complete_admission_and_cancellation_release_all_scratch() {
    let (h, g, c) = fixture();
    let space = Space { core: 2, active: 5 };
    let bytes = projection::workspace_bytes(3, 3, space).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    projection::run(&ctx, source(&h, &g, &c), space).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        projection::run(&short, source(&h, &g, &c), space)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        projection::run(&ctx, source(&h, &g, &c), space)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    for stage in [
        "determinant_bound_validate",
        "orbital_bound_one_body",
        "orbital_bound_two_body",
        "orbital_bound_symmetry",
        "hermitian_projection_core",
        "hermitian_projection_active",
        "hermitian_projection_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            projection::run(&live, source(&h, &g, &c), space)
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn witness() -> Vec<u64> {
    let (h, g, c) = fixture();
    let p = projection::run(
        &Ctx::new(),
        source(&h, &g, &c),
        Space { core: 2, active: 5 },
    )
    .unwrap();
    p.one_body
        .as_slice()
        .iter()
        .chain(&p.two_body)
        .chain(std::iter::once(&p.core_energy))
        .map(|v| v.to_bits())
        .collect()
}
#[test]
fn complete_operator_bits_are_stable_across_workers() {
    let baseline = witness();
    for workers in [1, 2, 8] {
        let tasks: Vec<_> = (0..workers).map(|_| std::thread::spawn(witness)).collect();
        for task in tasks {
            assert_eq!(task.join().unwrap(), baseline);
        }
    }
    println!(
        "Hermitian projection witness: {}",
        qemicore_common::hash::content_hash(&baseline, "hermitian-projection-bits/1")
            .unwrap()
            .to_hex()
    );
}
