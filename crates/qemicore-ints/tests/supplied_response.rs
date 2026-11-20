//! Supplied complete-core fixed-density response checks.
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::autodiff::response::{self, supplied};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

#[test]
fn supplied_hybrids_match_ordinary_fractions_and_reject_invalid_exchange() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0.2, -0.1, 1.7)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let a = Matrix::identity(2);
    let b = Matrix::square(2).axpy(0.3, &a).unwrap();
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.1, 0.2]];
    for exchange in [0., 0.23, 1.] {
        let ordinary =
            response::unrestricted::assemble_hybrid(&ctx, &mol, &basis, [&a, &b], &d, exchange)
                .unwrap();
        let mut core = Matrix::<Dual>::square(2);
        for i in 0..2 {
            for j in 0..2 {
                core.set(
                    i,
                    j,
                    Dual {
                        value: ordinary.core.get(i, j),
                        derivative: ordinary.core_derivative.get(i, j),
                    },
                );
            }
        }
        let got = supplied::assemble_hybrid(
            &ctx,
            &mol,
            &basis,
            [&a, &b],
            &d,
            &core,
            ordinary.nuclear,
            exchange,
        )
        .unwrap();
        for s in 0..2 {
            assert!(got.fock[s].axpy(-1., &ordinary.fock[s]).unwrap().max_abs() < 1e-12);
            assert!(
                got.fock_derivative[s]
                    .axpy(-1., &ordinary.fock_derivative[s])
                    .unwrap()
                    .max_abs()
                    < 1e-12
            );
        }
        assert_eq!(got.exact_exchange.to_bits(), exchange.to_bits());
    }
    assert_eq!(ctx.memory().used(), 0);
    for exchange in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert_eq!(
            supplied::assemble_hybrid(
                &ctx,
                &mol,
                &basis,
                [&a, &b],
                &d,
                &Matrix::<Dual>::square(2),
                Dual::constant(0.),
                exchange
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn supplied_spin_channels_match_native_ordinary_and_closed_shell_contractions() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0.2, -0.1, 1.7)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let a = Matrix::identity(2);
    let b = Matrix::square(2).axpy(0.3, &a).unwrap();
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.1, 0.2]];
    let ordinary = response::unrestricted::assemble(&ctx, &mol, &basis, [&a, &b], &d).unwrap();
    let mut core = Matrix::<Dual>::square(2);
    for i in 0..2 {
        for j in 0..2 {
            core.set(
                i,
                j,
                Dual {
                    value: ordinary.core.get(i, j),
                    derivative: ordinary.core_derivative.get(i, j),
                },
            );
        }
    }
    let got =
        supplied::assemble_uhf(&ctx, &mol, &basis, [&a, &b], &d, &core, ordinary.nuclear).unwrap();
    for spin in 0..2 {
        assert!(
            got.fock[spin]
                .axpy(-1., &ordinary.fock[spin])
                .unwrap()
                .max_abs()
                < 1e-12
        );
        assert!(
            got.fock_derivative[spin]
                .axpy(-1., &ordinary.fock_derivative[spin])
                .unwrap()
                .max_abs()
                < 1e-12
        );
    }
    assert_eq!(got.exact_exchange.to_bits(), 1.0_f64.to_bits());
    // Completely different supplied core and pair energy must pass through unchanged.
    let shift = Dual {
        value: 0.3,
        derivative: -0.2,
    };
    for i in 0..2 {
        for j in 0..2 {
            core.set(i, j, core.get(i, j) + shift);
        }
    }
    let shifted = supplied::assemble_uhf(&ctx, &mol, &basis, [&a, &b], &d, &core, shift).unwrap();
    assert_eq!(shifted.nuclear, shift);
    for spin in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (shifted.fock[spin].get(i, j) - got.fock[spin].get(i, j) - shift.value).abs()
                        < 1e-12
                );
                assert!(
                    (shifted.fock_derivative[spin].get(i, j)
                        - got.fock_derivative[spin].get(i, j)
                        - shift.derivative)
                        .abs()
                        < 1e-12
                );
            }
        }
    }
    let closed = supplied::assemble_uhf(&ctx, &mol, &basis, [&a, &a], &d, &core, shift).unwrap();
    let rhf = supplied::assemble_rhf(
        &ctx,
        &mol,
        &basis,
        &a.axpy(1., &a).unwrap(),
        &d,
        &core,
        shift,
    )
    .unwrap();
    for spin in 0..2 {
        assert!(closed.fock[spin].axpy(-1., &rhf.fock).unwrap().max_abs() < 1e-12);
        assert!(
            closed.fock_derivative[spin]
                .axpy(-1., &rhf.fock_derivative)
                .unwrap()
                .max_abs()
                < 1e-12
        );
    }
}

#[test]
fn supplied_spin_admission_and_bad_beta_are_checked() {
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = Matrix::identity(1);
    let core = Matrix::<Dual>::square(1);
    let nuclear = Dual::constant(0.);
    let peak = supplied::OUTPUT_BYTES + supplied::WORKSPACE_BYTES;
    let ctx = Ctx::new().with_memory_limit(peak);
    let r =
        supplied::assemble_uhf(&ctx, &mol, &basis, [&p, &p], &[[0.; 3]], &core, nuclear).unwrap();
    assert_eq!(ctx.memory().used(), supplied::OUTPUT_BYTES);
    drop(r);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        supplied::assemble_uhf(&short, &mol, &basis, [&p, &p], &[[0.; 3]], &core, nuclear)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for beta in [Matrix::square(2), {
        let mut m = p.clone();
        m.set(0, 0, f64::NAN);
        m
    }] {
        assert!(
            supplied::assemble_uhf(&ctx, &mol, &basis, [&p, &beta], &[[0.; 3]], &core, nuclear)
                .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        supplied::assemble_uhf(&ctx, &mol, &basis, [&p, &p], &[[0.; 3]], &core, nuclear)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_core_preserves_ordinary_channels_and_accepts_nonordinary_core() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0.2, 0.1, 1.7)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let density = Matrix::identity(2);
    let d = [[0.2, -0.1, 0.4], [-0.3, 0.2, 0.1]];
    let ordinary = response::assemble(&ctx, &mol, &basis, &density, &d).unwrap();
    let mut core = Matrix::<Dual>::square(2);
    for i in 0..2 {
        for j in 0..2 {
            core.set(
                i,
                j,
                Dual {
                    value: ordinary.core.get(i, j),
                    derivative: ordinary.core_derivative.get(i, j),
                },
            );
        }
    }
    let result =
        supplied::assemble_rhf(&ctx, &mol, &basis, &density, &d, &core, ordinary.nuclear).unwrap();
    for (a, b) in [
        (&result.overlap, &ordinary.overlap),
        (&result.overlap_derivative, &ordinary.overlap_derivative),
        (&result.fock, &ordinary.fock),
        (&result.fock_derivative, &ordinary.fock_derivative),
    ] {
        assert!(a.axpy(-1., b).unwrap().max_abs() < 1e-12);
    }
    for i in 0..2 {
        for j in 0..2 {
            core.set(
                i,
                j,
                core.get(i, j)
                    + Dual {
                        value: 0.3,
                        derivative: -0.2,
                    },
            );
        }
    }
    let changed = supplied::assemble_rhf(
        &ctx,
        &mol,
        &basis,
        &density,
        &d,
        &core,
        Dual {
            value: 9.,
            derivative: -7.,
        },
    )
    .unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((changed.fock.get(i, j) - result.fock.get(i, j) - 0.3).abs() < 1e-12);
            assert!(
                (changed.fock_derivative.get(i, j) - result.fock_derivative.get(i, j) + 0.2).abs()
                    < 1e-12
            );
        }
    }
    assert_eq!(
        changed.nuclear,
        Dual {
            value: 9.,
            derivative: -7.
        }
    );
}

#[test]
fn supplied_assembly_admission_and_invalid_inputs_release_memory() {
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let density = Matrix::identity(1);
    let core = Matrix::<Dual>::square(1);
    let d = [[0.; 3]];
    let nuclear = Dual::constant(0.);
    let peak = supplied::OUTPUT_BYTES + supplied::WORKSPACE_BYTES;
    let ctx = Ctx::new().with_memory_limit(peak);
    let result = supplied::assemble_rhf(&ctx, &mol, &basis, &density, &d, &core, nuclear).unwrap();
    assert_eq!(ctx.memory().used(), supplied::OUTPUT_BYTES);
    drop(result);
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(
        supplied::assemble_rhf(&ctx, &mol, &basis, &density, &d, &core, nuclear)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    for bad in [
        Dual {
            value: f64::NAN,
            derivative: 0.,
        },
        Dual {
            value: 0.,
            derivative: f64::INFINITY,
        },
    ] {
        assert!(supplied::assemble_rhf(&ctx, &mol, &basis, &density, &d, &core, bad).is_err());
        let mut matrix = core.clone();
        matrix.set(0, 0, bad);
        assert!(
            supplied::assemble_rhf(&ctx, &mol, &basis, &density, &d, &matrix, nuclear).is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(supplied::assemble_rhf(&ctx, &mol, &basis, &density, &[], &core, nuclear).is_err());
    assert!(
        supplied::assemble_rhf(&ctx, &mol, &basis, &Matrix::square(2), &d, &core, nuclear).is_err()
    );
    assert!(
        supplied::assemble_rhf(
            &ctx,
            &mol,
            &basis,
            &density,
            &d,
            &Matrix::square(2),
            nuclear
        )
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        supplied::assemble_rhf(&ctx, &mol, &basis, &density, &d, &core, nuclear)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
