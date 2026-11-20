//! Independent factor-model spectra, construction and proof-boundary checks.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::ConfidenceBasis,
};
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space,
    transformed::factorized::{self as bound, Active, Source},
};
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

fn matrix(v: f64) -> Matrix<f64> {
    Matrix::from_col_major(1, 1, vec![v]).unwrap()
}
fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>, Matrix<f64>) {
    let mut h = Matrix::square(3);
    let mut factors = vec![Matrix::square(3); 2];
    for p in 0..3 {
        for q in 0..3 {
            h.set(p, q, (p + q) as f64 / 4. - 1.);
            for (l, f) in factors.iter_mut().enumerate() {
                f.set(p, q, ((p + q + l) % 5) as f64 / 8. - 0.25);
            }
        }
    }
    (
        h,
        factors,
        Matrix::from_col_major(3, 3, vec![1., 0.5, 0., -0.5, 1., 0.5, 0.5, 0., 1.]).unwrap(),
    )
}
fn source<'a>(h: &'a Matrix<f64>, factors: &'a [Matrix<f64>], c: &'a Matrix<f64>) -> Source<'a> {
    Source {
        one_body: h,
        factors,
        coefficients: c,
    }
}
fn active(p: &bound::Hamiltonian) -> Active<'_> {
    Active {
        one_body: &p.one_body,
        factors: &p.factors,
        scalar_ha: p.core_energy,
    }
}
fn transform(h: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::square(c.cols());
    for p in 0..c.cols() {
        for q in 0..c.cols() {
            let mut v = 0.;
            for mu in 0..c.rows() {
                for nu in 0..c.rows() {
                    v += c.get(mu, p) * h.get(mu, nu) * c.get(nu, q);
                }
            }
            out.set(p, q, v);
        }
    }
    out
}
fn integral(factors: &[Matrix<f64>], p: usize, q: usize, r: usize, s: usize) -> f64 {
    factors.iter().map(|f| f.get(p, q) * f.get(r, s)).sum()
}
fn ground(h: &Matrix<f64>, factors: &[Matrix<f64>], sector: Sector) -> f64 {
    let n = h.rows();
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g[((p * n + q) * n + r) * n + s] = integral(factors, p, q, r, s);
                }
            }
        }
    }
    let full = qemicore_ops::jordan_wigner::hamiltonian(h, &g)
        .unwrap()
        .to_matrix()
        .unwrap();
    let states: Vec<_> = (0..1_usize << (2 * n))
        .filter(|&s| {
            (0..n).filter(|&p| s & (1 << (2 * p)) != 0).count() == sector.alpha
                && (0..n).filter(|&p| s & (2 << (2 * p)) != 0).count() == sector.beta
        })
        .collect();
    let mut block = Matrix::square(states.len());
    for (i, &p) in states.iter().enumerate() {
        for (j, &q) in states.iter().enumerate() {
            block.set(i, j, full.get(p, q));
        }
    }
    linalg::eigh(&Ctx::new(), &block).unwrap().0[0]
}
fn symmetric(p: &bound::Hamiltonian) {
    for f in std::iter::once(&p.one_body).chain(&p.factors) {
        for i in 0..f.rows() {
            for j in 0..f.rows() {
                assert_eq!(f.get(i, j).to_bits(), f.get(j, i).to_bits());
            }
        }
    }
}

#[test]
fn noncontiguous_core_construction_and_open_shell_spectra_match_independent_oracles() {
    let (h, f, c) = fixture();
    let one = transform(&h, &c);
    let two: Vec<_> = f.iter().map(|v| transform(v, &c)).collect();
    for core in 0..3 {
        let space = Space {
            core: 1 << core,
            active: 7 ^ (1 << core),
        };
        let ctx = Ctx::new();
        let p = bound::project(&ctx, source(&h, &f, &c), space).unwrap();
        symmetric(&p);
        assert!(
            (p.core_energy - 2. * one.get(core, core) - integral(&two, core, core, core, core))
                .abs()
                < 1e-12
        );
        let indices: Vec<_> = (0..3).filter(|&i| i != core).collect();
        for (i, &pp) in indices.iter().enumerate() {
            for (j, &qq) in indices.iter().enumerate() {
                let v = one.get(pp, qq) + 2. * integral(&two, pp, qq, core, core)
                    - integral(&two, pp, core, core, qq);
                assert!((p.one_body.get(i, j) - v).abs() < 1e-12);
                for (actual, expected) in p.factors.iter().zip(&two) {
                    assert!((actual.get(i, j) - expected.get(pp, qq)).abs() < 1e-12);
                }
            }
        }
        let e = bound::run(
            &ctx,
            source(&h, &f, &c),
            Sector { alpha: 2, beta: 1 },
            space,
            &[1., 0.],
            active(&p),
        )
        .unwrap();
        let delta = ground(&one, &two, Sector { alpha: 2, beta: 1 })
            - ground(&p.one_body, &p.factors, Sector { alpha: 1, beta: 0 })
            - p.core_energy;
        assert!(delta >= -e.minus_ha() - 1e-12 && delta <= e.plus_ha() + 1e-12);
        assert!(e.operator_mismatch_upper_ha() < 1e-10);
        assert_eq!(e.dimensions(), (9, 2));
        assert_eq!(
            (
                e.ao_functions(),
                e.orbitals(),
                e.source_factors(),
                e.active_factors()
            ),
            (3, 3, 2, 2)
        );
        assert_eq!(e.space(), space);
        assert_eq!(e.sector(), Sector { alpha: 2, beta: 1 });
        assert_eq!(e.active_scalar_ha().to_bits(), p.core_energy.to_bits());
        let term = e.term();
        assert_eq!(term.basis, ConfidenceBasis::Bound);
        assert_eq!((term.minus, term.plus), (e.minus_ha(), e.plus_ha()));
        assert!(term.source.unwrap().contains(bound::METHOD));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn actual_dropped_and_changed_factors_are_compared_even_for_full_selection() {
    let zero = matrix(0.);
    let c = matrix(1.);
    let source_factors = [matrix(0.5), matrix(0.25)];
    for actual_factors in [vec![], vec![matrix(0.5)], vec![matrix(1.)]] {
        let e = bound::run(
            &Ctx::new(),
            source(&zero, &source_factors, &c),
            Sector { alpha: 1, beta: 1 },
            Space { core: 0, active: 1 },
            &[1.],
            Active {
                one_body: &zero,
                factors: &actual_factors,
                scalar_ha: 0.,
            },
        )
        .unwrap();
        let delta = 0.3125 - integral(&actual_factors, 0, 0, 0, 0);
        assert_eq!(e.loss_upper_ha().to_bits(), 0_f64.to_bits());
        assert!(e.complement_lower_ha().is_none());
        assert_eq!(e.coupling_norm_upper_ha().to_bits(), 0_f64.to_bits());
        assert!(e.operator_mismatch_upper_ha() >= delta.abs());
        assert!(e.operator_mismatch_upper_ha() < delta.abs() + 1e-12);
        assert!(-e.minus_ha() <= delta && delta <= e.plus_ha());
    }
}

#[test]
fn electronic_scalar_is_included_once_with_both_correction_signs_and_extremes() {
    let zero = matrix(0.);
    let c = matrix(1.);
    for scalar in [
        -1e200,
        -2.,
        -f64::from_bits(1),
        0.,
        f64::from_bits(1),
        3.,
        1e200,
    ] {
        let e = bound::run(
            &Ctx::new(),
            source(&zero, &[], &c),
            Sector { alpha: 0, beta: 0 },
            Space { core: 0, active: 0 },
            &[1.],
            Active {
                one_body: &Matrix::square(0),
                factors: &[],
                scalar_ha: scalar,
            },
        )
        .unwrap();
        assert_eq!(
            e.operator_mismatch_upper_ha().to_bits(),
            scalar.abs().to_bits()
        );
        assert_eq!(e.active_scalar_ha().to_bits(), scalar.to_bits());
        assert!(-e.minus_ha() <= -scalar && -scalar <= e.plus_ha());
    }
}

#[test]
fn empty_frozen_rectangular_and_vacuum_spaces_keep_explicit_semantics() {
    let (h, f, c) = fixture();
    for space in [
        Space { core: 7, active: 0 },
        Space { core: 0, active: 7 },
        Space { core: 0, active: 0 },
    ] {
        let p = bound::project(&Ctx::new(), source(&h, &f, &c), space).unwrap();
        symmetric(&p);
        let count = space.core.count_ones() as usize;
        let e = bound::run(
            &Ctx::new(),
            source(&h, &f, &c),
            Sector {
                alpha: count,
                beta: count,
            },
            space,
            &[1.],
            active(&p),
        )
        .unwrap();
        assert_eq!(e.loss_upper_ha().to_bits(), 0_f64.to_bits());
        assert!(e.plus_ha() < 1e-10);
    }
    let c = Matrix::from_col_major(3, 2, vec![1., 0.5, 0., -0.5, 1., 0.5]).unwrap();
    symmetric(
        &bound::project(
            &Ctx::new(),
            source(&h, &f, &c),
            Space { core: 0, active: 3 },
        )
        .unwrap(),
    );
    let z = Matrix::square(0);
    let p = bound::project(
        &Ctx::new(),
        source(&z, &[], &z),
        Space { core: 0, active: 0 },
    )
    .unwrap();
    let e = bound::run(
        &Ctx::new(),
        source(&z, &[], &z),
        Sector { alpha: 0, beta: 0 },
        Space { core: 0, active: 0 },
        &[1.],
        active(&p),
    )
    .unwrap();
    assert_eq!((e.minus_ha(), e.plus_ha()), (0., 0.));
}

#[test]
fn maximum_factor_ao_and_target_dimensions_fit_without_an_ao_quartet_tensor() {
    let h = Matrix::square(32);
    let f = vec![h.clone(); bound::MAX_FACTORS];
    let mut c = Matrix::zeros(32, 8);
    for i in 0..8 {
        c.set(i, i, 1.);
    }
    let space = Space {
        core: 0,
        active: 255,
    };
    let sector = Sector { alpha: 0, beta: 0 };
    let bytes = bound::work_plan(32, 8, f.len(), f.len(), sector, space)
        .unwrap()
        .bytes;
    assert!(bytes < 16 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let p = bound::project(&ctx, source(&h, &f, &c), space).unwrap();
    assert_eq!(p.factors.len(), 1024);
    let e = bound::run(&ctx, source(&h, &f, &c), sector, space, &[1.], active(&p)).unwrap();
    assert_eq!((e.minus_ha(), e.plus_ha()), (0., 0.));
    assert_eq!(ctx.memory().used(), 0);

    // Nonzero maximum-rank accumulation: 1024 * (1/32)^2 = 1 exactly.
    let h = matrix(0.);
    let c = matrix(1.);
    let many = vec![matrix(1. / 32.); bound::MAX_FACTORS];
    for actual_factors in [vec![], vec![matrix(1.)]] {
        let e = bound::run(
            &Ctx::new(),
            source(&h, &many, &c),
            Sector { alpha: 1, beta: 1 },
            Space { core: 0, active: 1 },
            &[1.],
            Active {
                one_body: &h,
                factors: &actual_factors,
                scalar_ha: 0.,
            },
        )
        .unwrap();
        let expected = if actual_factors.is_empty() { 1. } else { 0. };
        assert!(e.plus_ha() >= expected && e.plus_ha() < expected + 1e-12);
    }
}

#[test]
fn malformed_asymmetric_and_nonfinite_inputs_and_unsupported_domains_refuse() {
    let (h, f, c) = fixture();
    let space = Space { core: 2, active: 5 };
    let sector = Sector { alpha: 2, beta: 1 };
    let ctx = Ctx::new();
    let p = bound::project(&ctx, source(&h, &f, &c), space).unwrap();
    let mut bad = h.clone();
    bad.set(0, 1, bad.get(0, 1).next_up());
    assert!(bound::project(&ctx, source(&bad, &f, &c), space).is_err());
    let mut badf = f.clone();
    let asymmetric = badf[0].get(0, 1).next_up();
    badf[0].set(0, 1, asymmetric);
    assert!(bound::project(&ctx, source(&h, &badf, &c), space).is_err());
    let mut badc = c.clone();
    badc.set(0, 0, f64::NAN);
    assert!(bound::project(&ctx, source(&h, &f, &badc), space).is_err());
    assert!(bound::project(&ctx, source(&h, &[matrix(0.)], &c), space).is_err());
    for trial in [vec![], vec![0., 0.], vec![1., f64::INFINITY]] {
        assert!(bound::run(&ctx, source(&h, &f, &c), sector, space, &trial, active(&p)).is_err());
    }
    let mut altered = p.factors.clone();
    let asymmetric = altered[0].get(0, 1).next_up();
    altered[0].set(0, 1, asymmetric);
    assert!(
        bound::run(
            &ctx,
            source(&h, &f, &c),
            sector,
            space,
            &[1., 0.],
            Active {
                factors: &altered,
                ..active(&p)
            }
        )
        .is_err()
    );
    assert!(
        bound::run(
            &ctx,
            source(&h, &f, &c),
            sector,
            space,
            &[1., 0.],
            Active {
                scalar_ha: f64::NAN,
                ..active(&p)
            }
        )
        .is_err()
    );
    assert!(bound::projection_workspace_bytes(33, 3, 2, space).is_err());
    assert!(bound::projection_workspace_bytes(8, 9, 2, space).is_err());
    assert!(bound::projection_workspace_bytes(3, 3, 1025, space).is_err());
    assert!(bound::work_plan(3, 3, 2, 1025, sector, space).is_err());
    assert!(
        bound::work_plan(
            8,
            8,
            0,
            0,
            Sector { alpha: 4, beta: 4 },
            Space {
                core: 0,
                active: 255
            }
        )
        .is_err()
    );
    assert!(bound::projection_workspace_bytes(3, usize::MAX, 2, space).is_err());
    assert!(bound::projection_workspace_bytes(3, 3, 2, Space { core: 2, active: 3 }).is_err());
    assert!(bound::projection_workspace_bytes(3, 3, 2, Space { core: 8, active: 0 }).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn tiny_factor_products_are_not_silently_zero_and_overflow_is_refused() {
    let h = matrix(0.);
    let c = matrix(1.);
    let space = Space { core: 0, active: 1 };
    let sector = Sector { alpha: 1, beta: 1 };
    let f = [matrix(f64::from_bits(1))];
    let e = bound::run(
        &Ctx::new(),
        source(&h, &f, &c),
        sector,
        space,
        &[1.],
        Active {
            one_body: &h,
            factors: &[],
            scalar_ha: 0.,
        },
    )
    .unwrap();
    assert!(e.plus_ha() > 0.);
    let f = [matrix(f64::MAX)];
    assert_eq!(
        bound::project(&Ctx::new(), source(&h, &f, &c), space)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        bound::run(
            &Ctx::new(),
            source(&h, &[], &c),
            sector,
            space,
            &[1.],
            Active {
                one_body: &h,
                factors: &f,
                scalar_ha: 0.
            }
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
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
fn exact_short_and_occupied_admission_release_scratch() {
    let (h, f, c) = fixture();
    let space = Space { core: 2, active: 5 };
    let sector = Sector { alpha: 2, beta: 1 };
    let projection = bound::projection_workspace_bytes(3, 3, 2, space).unwrap();
    let ctx = Ctx::new().with_memory_limit(projection);
    let p = bound::project(&ctx, source(&h, &f, &c), space).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        bound::project(
            &Ctx::new().with_memory_limit(projection - 1),
            source(&h, &f, &c),
            space
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        bound::project(&ctx, source(&h, &f, &c), space)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    let bytes = bound::work_plan(3, 3, 2, 2, sector, space).unwrap().bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    bound::run(
        &ctx,
        source(&h, &f, &c),
        sector,
        space,
        &[1., 0.],
        active(&p),
    )
    .unwrap();
    assert_eq!(
        bound::run(
            &Ctx::new().with_memory_limit(bytes - 1),
            source(&h, &f, &c),
            sector,
            space,
            &[1., 0.],
            active(&p)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        bound::run(
            &ctx,
            source(&h, &f, &c),
            sector,
            space,
            &[1., 0.],
            active(&p)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn all_live_cancellation_stages_release_scratch_without_publication() {
    let (h, f, c) = fixture();
    let space = Space { core: 2, active: 5 };
    let sector = Sector { alpha: 2, beta: 1 };
    let projection = bound::projection_workspace_bytes(3, 3, 2, space).unwrap();
    let bytes = bound::work_plan(3, 3, 2, 2, sector, space).unwrap().bytes;
    let p = bound::project(&Ctx::new(), source(&h, &f, &c), space).unwrap();
    for stage in [
        "factor_bound_validate",
        "orbital_bound_one_body",
        "factor_bound_transform",
        "factor_bound_products",
        "factor_bound_actual_products",
        "determinant_bound_assembly",
        "active_operator_compare",
        "active_operator_difference",
        "factor_bound_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            bound::run(
                &live,
                source(&h, &f, &c),
                sector,
                space,
                &[1., 0.],
                active(&p)
            )
            .unwrap_err()
            .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for stage in [
        "hermitian_projection_core",
        "hermitian_projection_active",
        "hermitian_projection_publish",
        "factor_bound_project",
        "factor_bound_project_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(projection);
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            bound::project(&live, source(&h, &f, &c), space)
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn witness() -> Vec<u64> {
    let (h, f, c) = fixture();
    let space = Space { core: 2, active: 5 };
    let p = bound::project(&Ctx::new(), source(&h, &f, &c), space).unwrap();
    let e = bound::run(
        &Ctx::new(),
        source(&h, &f, &c),
        Sector { alpha: 2, beta: 1 },
        space,
        &[1., 0.],
        active(&p),
    )
    .unwrap();
    let mut bits: Vec<_> = p
        .one_body
        .as_slice()
        .iter()
        .chain(p.factors.iter().flat_map(Matrix::as_slice))
        .map(|v| v.to_bits())
        .collect();
    bits.extend(
        [
            p.core_energy,
            e.trial_energy_upper_ha(),
            e.complement_lower_ha().unwrap(),
            e.coupling_norm_upper_ha(),
            e.loss_upper_ha(),
            e.operator_mismatch_upper_ha(),
            e.active_scalar_ha(),
            e.minus_ha(),
            e.plus_ha(),
        ]
        .map(f64::to_bits),
    );
    bits.extend(
        [
            e.ao_functions(),
            e.orbitals(),
            e.source_factors(),
            e.active_factors(),
            e.dimensions().0,
            e.dimensions().1,
            e.sector().alpha,
            e.sector().beta,
            e.space().core as usize,
            e.space().active as usize,
        ]
        .map(|v| v as u64),
    );
    bits
}
#[test]
fn complete_factor_operator_and_evidence_bits_match_across_workers() {
    let baseline = witness();
    for workers in [1, 2, 8] {
        let tasks: Vec<_> = (0..workers).map(|_| std::thread::spawn(witness)).collect();
        for task in tasks {
            assert_eq!(task.join().unwrap(), baseline);
        }
    }
    println!(
        "factor active bound witness: {}",
        qemicore_common::hash::content_hash(&baseline, "factor-active-bound-bits/1")
            .unwrap()
            .to_hex()
    );
}
