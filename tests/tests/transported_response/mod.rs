//! The same static-response checks for retained spectral and THC providers.
use super::*;
use qemicore_scf::cphf::{self, operators as response};

struct State {
    coefficients: [Matrix<f64>; 2],
    fock: [Matrix<f64>; 2],
    density: Matrix<f64>,
}

fn state(ctx: &Ctx, h: fb::Hamiltonian<'_>, s: fb::Settings, kind: u8) -> State {
    if kind == 0 {
        let r = fb::run_rhf(ctx, h, 1, s, None).unwrap();
        let fock = h
            .core
            .axpy(1., &h.interaction.build_g(ctx, &r.density).unwrap())
            .unwrap();
        return State {
            coefficients: [r.coefficients.clone(), r.coefficients],
            fock: [fock.clone(), fock],
            density: r.density,
        };
    }
    let occupation = Occupation { alpha: 2, beta: 1 };
    let (a, b, coefficients) = if kind == 1 {
        let r = fb::run_uhf(ctx, h, occupation, s, None).unwrap();
        (
            r.alpha.density,
            r.beta.density,
            [r.alpha.coefficients, r.beta.coefficients],
        )
    } else {
        let convention = if kind == 2 {
            Convention::Roothaan
        } else {
            Convention::Davidson
        };
        let r = fb::run_rohf(ctx, h, occupation, s, convention, None).unwrap();
        (
            r.density_alpha,
            r.density_beta,
            [r.coefficients.clone(), r.coefficients],
        )
    };
    let (ja, ka, jb, kb) = h.interaction.build_jk_pair(ctx, &a, &b).unwrap();
    let total = h.core.axpy(1., &ja.axpy(1., &jb).unwrap()).unwrap();
    State {
        coefficients,
        fock: [total.axpy(-1., &ka).unwrap(), total.axpy(-1., &kb).unwrap()],
        density: a.axpy(1., &b).unwrap(),
    }
}

fn solve(
    ctx: &Ctx,
    r: &State,
    kind: u8,
    provider: &dyn TwoElectron<Value = f64>,
    v: &[Matrix<f64>],
) -> cphf::Response {
    let f = [&r.fock[0], &r.fock[1]];
    let c = [&r.coefficients[0], &r.coefficients[1]];
    match kind {
        0 => response::solve_rhf(ctx, f[0], c[0], 1, provider, v),
        1 => response::solve_uhf(ctx, f, c, [2, 1], provider, v),
        _ => response::solve_rohf(ctx, f, c[0], [2, 1], provider, v),
    }
    .unwrap()
}

fn fields(c: &Matrix<f64>) -> [Matrix<f64>; 2] {
    [
        matrix([0.1, 0.3, -0.2, 0.3, -0.1, 0.4, -0.2, 0.4, 0.2]),
        matrix([-0.2, 0.1, 0.5, 0.1, 0.3, -0.1, 0.5, -0.1, 0.1]),
    ]
    .map(|v| project(&v, c))
}

fn expectation(p: &Matrix<f64>, v: &Matrix<f64>) -> f64 {
    let mut value = 0.;
    for i in 0..p.rows() {
        for j in 0..p.cols() {
            value += p.get(i, j) * v.get(j, i);
        }
    }
    value
}

fn response_bits(r: &cphf::Response) -> (Vec<Vec<u64>>, Vec<usize>, u64) {
    (
        r.tensor
            .iter()
            .map(|row| row.iter().map(|v| v.to_bits()).collect())
            .collect(),
        r.iterations.clone(),
        r.residual.to_bits(),
    )
}

#[test]
fn transported_static_response_matches_dense_oracle_and_same_provider_fields() {
    let owner = Ctx::new();
    let source = fit(&owner);
    for c in [
        frame(),
        Matrix::from_col_major(3, 2, vec![1., 0., 0.2, 0., 1., -0.1]).unwrap(),
    ] {
        let ctx = Ctx::new();
        let view = source.transform(&ctx, &c).unwrap();
        let s = settings(view.mean_field_workspace_bytes().unwrap());
        let overlap = project(&Matrix::identity(3), &c);
        let core = project(&core(), &c);
        let oracle = dense(&owner, &source, &c);
        let v = fields(&c);
        for kind in 0..4 {
            let reference = state(&ctx, hamiltonian(&overlap, &core, &view), s, kind);
            let held = ctx.memory().used();
            let actual = solve(&ctx, &reference, kind, &view, &v);
            assert_eq!(ctx.memory().used(), held);
            let expected = solve(&ctx, &reference, kind, &oracle, &v);
            for i in 0..2 {
                for j in 0..2 {
                    assert!((actual.tensor[i][j] - expected.tensor[i][j]).abs() < 1e-10);
                }
            }
            for step in [1e-4, 5e-5] {
                for (i, applied) in v.iter().enumerate() {
                    let plus_core = core.axpy(step, applied).unwrap();
                    let minus_core = core.axpy(-step, applied).unwrap();
                    let plus = state(&ctx, hamiltonian(&overlap, &plus_core, &view), s, kind);
                    let minus = state(&ctx, hamiltonian(&overlap, &minus_core, &view), s, kind);
                    for (j, measured) in v.iter().enumerate() {
                        let finite = -(expectation(&plus.density, measured)
                            - expectation(&minus.density, measured))
                            / (2. * step);
                        assert!(
                            (actual.tensor[i][j] - finite).abs() < 2e-6,
                            "kind {kind}, n {}, ({i},{j}), step {step}: {} vs {finite}",
                            c.cols(),
                            actual.tensor[i][j]
                        );
                    }
                }
            }
        }
        drop(view);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn transported_static_response_keeps_thread_bits_and_live_provider_ownership() {
    let owner = Ctx::new();
    let source = fit(&owner);
    let ctx = Ctx::new();
    let c = frame();
    let view = source.transform(&ctx, &c).unwrap();
    let s = settings(view.mean_field_workspace_bytes().unwrap());
    let overlap = project(&Matrix::identity(3), &c);
    let core = project(&core(), &c);
    let v = fields(&c);
    for kind in 0..4 {
        let reference = state(&ctx, hamiltonian(&overlap, &core, &view), s, kind);
        let held = ctx.memory().used();
        assert!(held > 0);
        let expected = solve(&ctx, &reference, kind, &view, &v);
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| solve(&ctx, &reference, kind, &view, &v));
            assert_eq!(response_bits(&actual), response_bits(&expected));
            assert_eq!(ctx.memory().used(), held);
        }
    }
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
}
