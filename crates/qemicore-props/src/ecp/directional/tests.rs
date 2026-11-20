use super::*;
use qemicore_basis::ecp_library;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const D: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
fn pair(charge: i32) -> PairedBasis {
    let mol = qemicore_mol::io::xyz::parse(
        "Na 0.1 -0.2 0.3\nCl 0.8 0.4 2.4",
        charge,
        if charge == 0 { 1 } else { 2 },
    )
    .unwrap();
    ecp_library::build(&Ctx::new(), "LANL2DZ", &mol).unwrap()
}
fn density(pair: &PairedBasis) -> Matrix<f64> {
    let mut p = Matrix::zeros(16, 16);
    p.set(0, 0, 0.5);
    p.set(8, 8, 7.5 - f64::from(pair.molecule().charge));
    p
}
fn moved(pair: &PairedBasis, h: f64, d: &[[f64; 3]]) -> PairedBasis {
    let mut m = pair.molecule().clone();
    for (a, d) in m.atoms.iter_mut().zip(d) {
        a.position.x += h * d[0];
        a.position.y += h * d[1];
        a.position.z += h * d[2];
    }
    ecp_library::build(&Ctx::new(), "LANL2DZ", &m).unwrap()
}
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a:e} != {b:e}; gate {t:e}");
}

#[test]
fn independent_effective_point_charges_and_two_step_native_moments() {
    let ctx = Ctx::new();
    for charge in [0, 1] {
        let pair = pair(charge);
        let p = density(&pair);
        let mut dp = Matrix::zeros(16, 16);
        dp.set(0, 0, 0.13);
        dp.set(8, 8, -0.13);
        let got = evaluate(&ctx, &pair, &p, &dp, &D).unwrap();
        near(got.electron_count, 8. - f64::from(charge), 1e-12);
        near(got.electron_count_derivative, 0., 1e-12);
        let old = super::super::moments(&ctx, &pair, &p).unwrap();
        for k in 0..3 {
            let ra = pair.molecule().atoms[0].position;
            let rb = pair.molecule().atoms[1].position;
            let r = [[ra.x, ra.y, ra.z], [rb.x, rb.y, rb.z]];
            let fixed =
                0.5 * D[0][k] + (-0.5 + f64::from(charge)) * D[1][k] + 0.13 * (r[1][k] - r[0][k]);
            let od = (11. * D[0][k] + 17. * D[1][k]) / 28.;
            near(got.dipole.au[k], old.dipole.au[k], 2e-11);
            near(got.fixed_origin_derivative[k], fixed, 2e-11);
            near(got.origin_derivative[k], od, 1e-15);
            near(
                got.moving_origin_derivative[k],
                fixed - f64::from(charge) * od,
                2e-11,
            );
        }
        for h in [1e-4, 5e-5] {
            let value = |h| {
                super::super::moments(&ctx, &moved(&pair, h, &D), &p.axpy(h, &dp).unwrap())
                    .unwrap()
                    .dipole
            };
            let (a, b) = (value(h), value(-h));
            for k in 0..3 {
                near(
                    (a.au[k] - b.au[k]) / (2. * h),
                    got.moving_origin_derivative[k],
                    2e-8,
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn charged_translation_and_joint_rotation_preserve_origin_conventions() {
    let ctx = Ctx::new();
    let pair = pair(1);
    let p = density(&pair);
    let dp = Matrix::zeros(16, 16);
    let t = [0.2, -0.3, 0.4];
    let got = evaluate(&ctx, &pair, &p, &dp, &[t; 2]).unwrap();
    for (k, x) in t.into_iter().enumerate() {
        near(got.fixed_origin_derivative[k], x, 2e-11);
        near(got.moving_origin_derivative[k], 0., 2e-11);
    }
    let original = evaluate(&ctx, &pair, &p, &dp, &D).unwrap();
    let mut m = pair.molecule().clone();
    for a in &mut m.atoms {
        let r = a.position;
        a.position = Point::bohr(-r.y, r.x, r.z);
    }
    let rotated = ecp_library::build(&ctx, "LANL2DZ", &m).unwrap();
    let d = D.map(|v| [-v[1], v[0], v[2]]);
    let got = evaluate(&ctx, &rotated, &p, &dp, &d).unwrap();
    for (k, (j, s)) in [(1, -1.), (0, 1.), (2, 1.)].into_iter().enumerate() {
        near(got.dipole.au[k], s * original.dipole.au[j], 2e-11);
        near(
            got.moving_origin_derivative[k],
            s * original.moving_origin_derivative[j],
            2e-11,
        );
        near(
            got.fixed_origin_derivative[k],
            s * original.fixed_origin_derivative[j],
            2e-11,
        );
    }
}

fn metric(ctx: &Ctx, pair: &PairedBasis) -> Matrix<f64> {
    MdEngine
        .one_electron(
            ctx,
            pair.molecule(),
            pair.basis(),
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap()
}
fn scaled(p: &Matrix<f64>, x: f64) -> Matrix<f64> {
    Matrix::from_col_major(
        p.rows(),
        p.cols(),
        p.as_slice().iter().map(|v| v * x).collect(),
    )
    .unwrap()
}

#[test]
fn iron_d_and_off_diagonal_metric_density_product_rule_matches_two_steps() {
    let ctx = Ctx::new();
    let mut m = pair(1).molecule().clone();
    m.atoms[0].z = 26;
    m.multiplicity = 1;
    let pair = ecp_library::build(&ctx, "LANL2DZ", &m).unwrap();
    let n = pair.basis().n_functions();
    let mut raw = Matrix::identity(n);
    raw.set(0, 1, 0.07);
    raw.set(1, 0, 0.07);
    raw.set(12, 14, -0.03);
    raw.set(14, 12, -0.03);
    let mut draw = Matrix::zeros(n, n);
    draw.set(0, 1, 0.02);
    draw.set(1, 0, 0.02);
    let overlap = moments::assemble(
        &ctx,
        &m,
        pair.basis(),
        [0; 3],
        Point::bohr(0., 0., 0.),
        &D,
        [0.; 3],
    )
    .unwrap();
    let mut dual = Matrix::<Dual>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            dual.set(
                i,
                j,
                Dual {
                    value: raw.get(i, j),
                    derivative: draw.get(i, j),
                },
            );
        }
    }
    let count = crate::expectation::density_matrix(&ctx, &dual, overlap.matrix()).unwrap();
    let ne = (pair.occupation().alpha + pair.occupation().beta) as f64;
    let p = scaled(&raw, ne / count.value);
    let dp = scaled(&draw, ne / count.value)
        .axpy(-count.derivative / count.value, &p)
        .unwrap();
    let got = evaluate(&ctx, &pair, &p, &dp, &D).unwrap();
    near(got.electron_count, ne, 2e-12);
    near(got.electron_count_derivative, 0., 2e-12);
    for h in [1e-4, 5e-5] {
        let value = |h| {
            let pair = moved(&pair, h, &D);
            let raw = raw.axpy(h, &draw).unwrap();
            let n = crate::expectation::density_matrix(&ctx, &raw, &metric(&ctx, &pair)).unwrap();
            super::super::moments(&ctx, &pair, &scaled(&raw, ne / n))
                .unwrap()
                .dipole
        };
        let (a, b) = (value(h), value(-h));
        for k in 0..3 {
            near(
                (a.au[k] - b.au[k]) / (2. * h),
                got.moving_origin_derivative[k],
                3e-8,
            );
        }
    }
}

#[test]
fn all_electron_pair_reduces_to_existing_directional_api() {
    let ctx = Ctx::new();
    let m = Molecule::new(
        vec![qemicore_mol::Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let n = pair.basis().n_functions();
    let mut p = Matrix::zeros(n, n);
    p.set(0, 0, 2.);
    let dp = Matrix::zeros(n, n);
    let d = [[0.2, -0.3, 0.4]];
    let got = evaluate(&ctx, &pair, &p, &dp, &d).unwrap();
    let old = crate::dipole::directional::evaluate(&ctx, &m, pair.basis(), &p, &dp, &d).unwrap();
    for k in 0..3 {
        near(got.dipole.au[k], old.dipole.au[k], 1e-12);
        near(
            got.fixed_origin_derivative[k],
            old.fixed_origin_derivative[k],
            1e-12,
        );
        near(
            got.moving_origin_derivative[k],
            old.moving_origin_derivative[k],
            1e-12,
        );
    }
}

#[test]
fn wrong_count_nonconserving_and_malformed_inputs_are_refused_without_repair() {
    let ctx = Ctx::new();
    let pair = pair(0);
    let p = density(&pair);
    let zero = Matrix::zeros(16, 16);
    for bad in [Matrix::zeros(1, 1), Matrix::identity(16), scaled(&p, 2.)] {
        assert!(evaluate(&ctx, &pair, &bad, &zero, &D).is_err());
        assert!(evaluate(&ctx, &pair, &p, &bad, &D).is_err());
    }
    for (i, j, x) in [(0, 1, 0.1), (0, 0, f64::NAN), (0, 0, f64::INFINITY)] {
        let mut bad = zero.clone();
        bad.set(i, j, x);
        assert!(evaluate(&ctx, &pair, &p, &bad, &D).is_err());
    }
    assert!(evaluate(&ctx, &pair, &p, &zero, &D[..1]).is_err());
    assert!(evaluate(&ctx, &pair, &p, &zero, &[[f64::NAN; 3]; 2]).is_err());
    assert!(evaluate(&ctx, &pair, &p, &zero, &[[f64::MAX; 3]; 2]).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct Watch {
    root: Ctx,
    stage: &'static str,
    leave: bool,
    seen: AtomicUsize,
}

#[test]
fn accepted_metric_residuals_are_retained_in_both_origin_channels() {
    let ctx = Ctx::new();
    let pair = pair(1);
    let mut p = density(&pair);
    p.set(0, 0, p.get(0, 0) + 5e-8);
    let mut dp = Matrix::zeros(16, 16);
    dp.set(0, 0, 2e-8);
    let got = evaluate(&ctx, &pair, &p, &dp, &D).unwrap();
    near(got.electron_count, 7. + 5e-8, 2e-12);
    near(got.electron_count_derivative, 2e-8, 2e-14);
    for k in 0..3 {
        let q = 8. - got.electron_count;
        near(
            got.fixed_origin_au[k],
            got.dipole.au[k] + q * got.dipole.origin[k],
            1e-14,
        );
        near(
            got.fixed_origin_derivative[k],
            got.moving_origin_derivative[k] + q * got.origin_derivative[k]
                - got.electron_count_derivative * got.dipole.origin[k],
            1e-14,
        );
    }
}

#[test]
fn supplied_direction_and_density_tangent_are_linear_with_exact_zero_limit() {
    let ctx = Ctx::new();
    let pair = pair(1);
    let p = density(&pair);
    let mut dp = Matrix::zeros(16, 16);
    dp.set(0, 0, 0.13);
    dp.set(8, 8, -0.13);
    let a = evaluate(&ctx, &pair, &p, &dp, &D).unwrap();
    for scale in [0., -0.7, 2.] {
        let d = D.map(|v| v.map(|v| scale * v));
        let b = evaluate(&ctx, &pair, &p, &scaled(&dp, scale), &d).unwrap();
        assert_eq!(a.dipole, b.dipole);
        for k in 0..3 {
            near(
                b.fixed_origin_derivative[k],
                scale * a.fixed_origin_derivative[k],
                2e-13,
            );
            near(
                b.moving_origin_derivative[k],
                scale * a.moving_origin_derivative[k],
                2e-13,
            );
        }
    }
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if !p.stage.contains("ecp-dipole-response/") {
            return;
        }
        assert_eq!(self.root.memory().used(), WORKSPACE_BYTES);
        if !p.stage.ends_with(self.stage) {
            return;
        }
        let leave = match p.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        if leave == self.leave {
            self.seen.fetch_add(1, Ordering::SeqCst);
            self.root.cancel_token().cancel();
        }
    }
}
#[test]
fn exact_short_parent_admission_and_every_stage_cancellation_refund() {
    let pair = pair(0);
    let p = density(&pair);
    let dp = Matrix::zeros(16, 16);
    assert_eq!(
        workspace_bytes(&Ctx::new(), &pair).unwrap(),
        WORKSPACE_BYTES
    );
    let expected = evaluate(&Ctx::new(), &pair, &p, &dp, &D).unwrap();
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(
        evaluate(&short, &pair, &p, &dp, &D).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let held = exact.reserve_memory(1).unwrap();
    assert!(evaluate(&exact, &pair, &p, &dp, &D).is_err());
    drop(held);
    assert_eq!(evaluate(&exact, &pair, &p, &dp, &D).unwrap(), expected);
    assert_eq!(exact.memory().used(), 0);
    let quota = exact.reserve_memory(WORKSPACE_BYTES).unwrap();
    assert_eq!(
        evaluate(&quota.child("nested"), &pair, &p, &dp, &D).unwrap(),
        expected
    );
    drop(quota);
    assert_eq!(exact.memory().used(), 0);
    for stage in ["evaluate", "overlap", "dipole-x", "dipole-y", "dipole-z"] {
        for leave in [false, true] {
            let root = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
            let watch = Arc::new(Watch {
                root: root.clone(),
                stage,
                leave,
                seen: AtomicUsize::new(0),
            });
            let ctx = root.with_progress(watch.clone());
            assert_eq!(
                evaluate(&ctx, &pair, &p, &dp, &D).unwrap_err().code(),
                "CANCELLED"
            );
            assert!(watch.seen.load(Ordering::SeqCst) > 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        evaluate(&cancelled, &pair, &p, &dp, &D).unwrap_err().code(),
        "CANCELLED"
    );
}
