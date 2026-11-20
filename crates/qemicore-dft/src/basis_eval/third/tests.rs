use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

#[test]
fn scalar_generic_kernel_preserves_primal_bits_and_validates_one_more_derivative() {
    use qemicore_tensor::dual::Dual;
    let ctx = Ctx::new();
    let point = [0.43, -0.61, 0.87];
    for shell in &basis().shells {
        let mut value = vec![0.; shell.size() * 10];
        let mut dual = vec![Dual::constant(0.); shell.size() * 10];
        shell_third(&ctx, shell, point, &mut value).unwrap();
        shell_third(
            &ctx,
            shell,
            [
                Dual::variable(point[0]),
                Dual::constant(point[1]),
                Dual::constant(point[2]),
            ],
            &mut dual,
        )
        .unwrap();
        for (v, d) in value.iter().zip(&dual) {
            assert_eq!(v.to_bits(), d.value.to_bits());
        }
        // Fourth-order x tangents are separately validated; generic nesting is
        // not, by itself, evidence for unrestricted higher derivative orders.
        // Predetermined gate at BOTH steps: 2e-6 absolute + 2e-6 relative.
        for step in [2e-5, 1e-5] {
            let mut plus = value.clone();
            let mut minus = value.clone();
            shell_third(
                &ctx,
                shell,
                [point[0] + step, point[1], point[2]],
                &mut plus,
            )
            .unwrap();
            shell_third(
                &ctx,
                shell,
                [point[0] - step, point[1], point[2]],
                &mut minus,
            )
            .unwrap();
            for ((p, m), d) in plus.iter().zip(&minus).zip(&dual) {
                let fd = (p - m) / (2. * step);
                assert!((fd - d.derivative).abs() < 2e-6 + 2e-6 * fd.abs());
            }
        }
    }
    // Independent fourth derivative of a primitive s Gaussian at its center:
    // d^4 phi/dx^4 = 12*a^2*phi(0).
    let shell = Shell::new(0, vec![0.7], &[1.], Point::bohr(0., 0., 0.), 0).unwrap();
    let mut out = [Dual::constant(0.); 10];
    shell_third(
        &ctx,
        &shell,
        [Dual::variable(0.), Dual::constant(0.), Dual::constant(0.)],
        &mut out,
    )
    .unwrap();
    assert!((out[0].derivative - 12. * 0.7 * 0.7 * shell.coefficients[0]).abs() < 2e-12);
}

fn basis() -> BasisSet {
    let mut shells = Vec::new();
    for l in 0..=6 {
        for pure in [false, true] {
            let mut shell = Shell::new(
                l,
                vec![1.3, 0.4],
                &[0.7, -0.2],
                Point::bohr(0.1, -0.2, 0.3),
                0,
            )
            .unwrap();
            shell.pure = pure;
            shells.push(shell);
        }
    }
    BasisSet {
        name: "third derivative s-through-i".into(),
        shells,
    }
}

#[test]
fn every_cartesian_triple_matches_two_step_hessian_differences() {
    let ctx = Ctx::new();
    let basis = basis();
    let points = [
        Point::bohr(0.1, -0.2, 0.3),
        Point::bohr(0.43, -0.61, 0.87),
        Point::bohr(-0.67, 0.29, -0.41),
    ];
    let table = evaluate(&ctx, &basis, &points).unwrap();
    assert_eq!(table.functions(), basis.n_functions());
    assert_eq!(table.points(), points.len());
    // Fixed before execution: BOTH 2e-5 and 1e-5 Bohr steps must satisfy
    // 2e-7 absolute + 2e-7 relative, across every shell and Cartesian triple.
    for step in [2e-5, 1e-5] {
        for axis in 0..3 {
            let displaced = |sign: f64| {
                points.map(|p| {
                    let mut xyz = [p.x, p.y, p.z];
                    xyz[axis] += sign * step;
                    Point::bohr(xyz[0], xyz[1], xyz[2])
                })
            };
            let plus = crate::basis_eval::hessians(&ctx, &basis, &displaced(1.)).unwrap();
            let minus = crate::basis_eval::hessians(&ctx, &basis, &displaced(-1.)).unwrap();
            for p in 0..points.len() {
                for mu in 0..basis.n_functions() {
                    for a in 0..3 {
                        for b in 0..3 {
                            let offset = (p * basis.n_functions() + mu) * 6
                                + crate::basis_eval::HESSIAN_INDEX[a][b];
                            let expected = (plus[offset] - minus[offset]) / (2. * step);
                            let actual = table.get(p, mu, [a, b, axis]);
                            assert!(
                                (actual - expected).abs() < 2e-7 + 2e-7 * expected.abs(),
                                "step={step} point={p} mu={mu} axes={a},{b},{axis}: {actual} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn packed_indices_translation_center_sign_and_thread_bits() {
    let ctx = Ctx::new();
    let basis = basis();
    let points = [
        Point::bohr(0.25, -0.375, 0.5),
        Point::bohr(-0.75, 0.25, -0.5),
    ];
    let table = evaluate(&ctx, &basis, &points).unwrap();
    for (component, [a, b, c]) in COMPONENTS.into_iter().enumerate() {
        for axes in [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ] {
            assert_eq!(INDEX[axes[0]][axes[1]][axes[2]], component);
        }
    }
    let shift = [1., -2., 0.5];
    let mut moved = basis.clone();
    for shell in &mut moved.shells {
        shell.center = Point::bohr(
            shell.center.x + shift[0],
            shell.center.y + shift[1],
            shell.center.z + shift[2],
        );
    }
    let moved_points = points.map(|p| Point::bohr(p.x + shift[0], p.y + shift[1], p.z + shift[2]));
    let translated = evaluate(&ctx, &moved, &moved_points).unwrap();
    for (a, b) in table.values().iter().zip(translated.values()) {
        assert!((a - b).abs() < 2e-12 * a.abs().max(1.));
    }
    // A basis-center derivative reverses the sign of a spatial derivative.
    for step in [2e-5, 1e-5] {
        let at = |sign: f64| {
            let mut moved = basis.clone();
            for shell in &mut moved.shells {
                shell.center.x += sign * step;
            }
            crate::basis_eval::hessians(&ctx, &moved, &points).unwrap()
        };
        let plus = at(1.);
        let minus = at(-1.);
        for p in 0..points.len() {
            for mu in 0..basis.n_functions() {
                for [a, b] in [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]] {
                    let i =
                        (p * basis.n_functions() + mu) * 6 + crate::basis_eval::HESSIAN_INDEX[a][b];
                    let fd = (plus[i] - minus[i]) / (2. * step);
                    assert!((fd + table.get(p, mu, [0, a, b])).abs() < 2e-7 + 2e-7 * fd.abs());
                }
            }
        }
    }
    let bits: Vec<_> = table.values().iter().map(|v| v.to_bits()).collect();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| evaluate(&ctx, &basis, &points).unwrap());
        assert_eq!(
            bits,
            actual
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

struct CancelAtEntry(Ctx);
impl ProgressSink for CancelAtEntry {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("basis-third-derivatives") && matches!(event.detail, Detail::Enter)
        {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_and_short_workspace_retained_storage_and_live_cancel() {
    let basis = BasisSet {
        name: "single s".into(),
        shells: vec![Shell::new(0, vec![0.7], &[1.], Point::bohr(0., 0., 0.), 0).unwrap()],
    };
    let points = vec![Point::bohr(0.2, -0.3, 0.4); 14_000];
    let output = output_bytes(1, points.len()).unwrap();
    let peak = workspace_bytes(1, points.len()).unwrap();
    assert!(output >= MIB && peak > output);
    let ctx = Ctx::new().with_memory_limit(peak);
    let table = evaluate(&ctx, &basis, &points).unwrap();
    assert_eq!(ctx.memory().used(), output);
    drop(table);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        evaluate(&short, &basis, &points).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let watcher = ctx.clone();
    let ctx = ctx.with_progress(Arc::new(CancelAtEntry(watcher)));
    assert_eq!(
        evaluate(&ctx, &basis, &points).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_inputs_overflow_empty_points_and_nonfinite_arithmetic() {
    let ctx = Ctx::new();
    let basis = basis();
    let p = [Point::bohr(0.2, -0.3, 0.4)];
    for case in 0..7 {
        let mut bad = basis.clone();
        match case {
            0 => bad.shells.clear(),
            1 => bad.shells[0].l = 7,
            2 => bad.shells[0].coefficients.clear(),
            3 => bad.shells[0].exponents[0] = -1.,
            4 => bad.shells[0].coefficients[0] = f64::NAN,
            5 => bad.shells[0].center.x = f64::INFINITY,
            _ => bad.shells[0].exponents.clear(),
        }
        assert_eq!(
            evaluate(&ctx, &bad, &p).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        evaluate(&ctx, &basis, &[Point::bohr(f64::NAN, 0., 0.)])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    for (n, p) in [(0, 1), (usize::MAX, usize::MAX), (usize::MAX, 1)] {
        assert!(workspace_bytes(n, p).is_err());
    }
    let empty = evaluate(&ctx, &basis, &[]).unwrap();
    assert!(empty.values().is_empty());
    assert_eq!(ctx.memory().used(), 0);
    let mut bad = basis.clone();
    bad.shells[0].exponents[0] = f64::MAX;
    assert_eq!(evaluate(&ctx, &bad, &p).unwrap_err().code(), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(evaluate(&ctx, &basis, &p).unwrap_err().code(), "CANCELLED");
}
