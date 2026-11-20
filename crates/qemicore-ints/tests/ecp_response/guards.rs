use super::*;

#[test]
fn supplied_channels_spins_seeds_geometry_and_exchange_are_checked_before_allocation() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(false, false);
    let p = densities(b.n_functions());
    let make = || {
        terms(
            &ctx,
            &m,
            &b,
            &[semilocal::Site {
                atom: 0,
                potential: &ecp,
            }],
            env(),
            &D,
        )
    };
    let t = make();
    let exact = Ctx::new().with_memory_limit(model::OUTPUT_BYTES + model::WORKSPACE_BYTES);
    for slot in 0..4 {
        let mut bad = make();
        match slot {
            0 => bad.hamiltonian.attraction = Matrix::square(1),
            1 => bad.attraction_derivative.set(0, 0, f64::NAN),
            2 => bad.hamiltonian.nuclear_repulsion = f64::INFINITY,
            _ => bad.nuclear_repulsion_derivative = f64::NAN,
        }
        assert_eq!(
            model::assemble_uhf(&exact, &m, &b, [&p[0], &p[1]], &D, &bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(exact.memory().used(), 0);
    }
    for derivative in [false, true] {
        let mut bad = make();
        let v = if derivative {
            &mut bad.attraction_derivative
        } else {
            &mut bad.hamiltonian.attraction
        };
        v.set(0, 1, 42.);
        assert!(model::assemble_rhf(&exact, &m, &b, &p[0], &D, &bad).is_err());
    }
    for slot in 0..2 {
        for case in 0..3 {
            let mut bad = p.clone();
            match case {
                0 => bad[slot] = Matrix::square(1),
                1 => bad[slot].set(0, 0, f64::NAN),
                _ => bad[slot].set(0, 1, 42.),
            }
            assert!(model::assemble_uhf(&exact, &m, &b, [&bad[0], &bad[1]], &D, &t).is_err());
            assert_eq!(exact.memory().used(), 0);
        }
    }
    for d in [&[][..], &[[f64::NAN; 3]; 2][..], &[[1.01; 3]; 2][..]] {
        assert!(model::assemble_rhf(&exact, &m, &b, &p[0], d, &t).is_err());
    }
    for x in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert!(model::assemble_hybrid(&exact, &m, &b, [&p[0], &p[1]], &D, &t, x).is_err());
    }
    let mut bad = b.clone();
    bad.shells[0].atom = usize::MAX;
    assert!(model::assemble_rhf(&exact, &m, &bad, &p[0], &D, &t).is_err());
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn output_ownership_exact_short_live_ancestor_numeric_and_cancellation_refund() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(false, false);
    let p = densities(b.n_functions());
    let t = terms(
        &ctx,
        &m,
        &b,
        &[semilocal::Site {
            atom: 0,
            potential: &ecp,
        }],
        env(),
        &D,
    );
    let peak = model::OUTPUT_BYTES + model::WORKSPACE_BYTES;
    let exact = Ctx::new().with_memory_limit(peak);
    let got = model::assemble_uhf(&exact, &m, &b, [&p[0], &p[1]], &D, &t).unwrap();
    assert_eq!(exact.memory().used(), model::OUTPUT_BYTES);
    assert_eq!(
        model::assemble_uhf(&exact, &m, &b, [&p[0], &p[1]], &D, &t)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), model::OUTPUT_BYTES);
    drop(got);
    assert_eq!(exact.memory().used(), 0);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        model::assemble_rhf(&exact, &m, &b, &p[0], &D, &t)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        model::assemble_rhf(&short, &m, &b, &p[0], &D, &t)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(peak);
    let funded = parent.reserve_memory(peak).unwrap();
    let got = model::assemble_uhf(&funded, &m, &b, [&p[0], &p[1]], &D, &t).unwrap();
    assert_eq!(funded.memory().used(), model::OUTPUT_BYTES);
    assert_eq!(parent.memory().used(), peak);
    drop(got);
    assert_eq!(funded.memory().used(), 0);
    drop(funded);
    assert_eq!(parent.memory().used(), 0);
    let mut huge = p.clone();
    huge[0].set(0, 0, f64::MAX);
    huge[1].set(0, 0, f64::MAX);
    assert!(model::assemble_uhf(&exact, &m, &b, [&huge[0], &huge[1]], &D, &t).is_err());
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(
        model::assemble_rhf(&exact, &m, &b, &p[0], &D, &t)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
}
