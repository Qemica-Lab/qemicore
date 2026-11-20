use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_basis::Shell;
use qemicore_mol::{Atom, Point};

fn fixture(pure: bool) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.2, 0.4, -0.1)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "position proof".into(),
        shells: [0, 1, 2]
            .map(|l| {
                let atom = usize::from(l == 1);
                let mut s = Shell::new(
                    l,
                    vec![0.8, 0.3],
                    &[0.6, 0.4],
                    mol.atoms[atom].position,
                    atom,
                )
                .unwrap();
                s.pure = pure;
                s
            })
            .to_vec(),
    };
    (mol, basis)
}

#[test]
fn spd_position_values_keep_bits_and_tangents_match_two_native_steps() {
    let ctx = Ctx::new();
    let direction = [[0.2, -0.1, 0.3], [-0.4, 0.2, 0.1]];
    for pure in [false, true] {
        let (mol, basis) = fixture(pure);
        let result = assemble(&ctx, &mol, &basis, &direction).unwrap();
        for axis in Axis::ALL {
            let value = |b: &BasisSet| {
                MdEngine
                    .one_electron(
                        &ctx,
                        &mol,
                        b,
                        OneElectronOperator::Dipole(axis),
                        Derivative::Value,
                    )
                    .unwrap()
            };
            let expected = value(&basis);
            let got = &result.axes[axis.index()];
            for (a, b) in got.as_slice().iter().zip(expected.as_slice()) {
                assert_eq!(a.value.to_bits(), b.to_bits());
            }
            // Predeclared absolute derivative tolerance 2e-8, two steps.
            for step in [1e-5, 5e-6] {
                let moved = |h: f64| {
                    let mut b = basis.clone();
                    for shell in &mut b.shells {
                        let r = shell.center;
                        let d = direction[shell.atom];
                        shell.center = Point::bohr(r.x + h * d[0], r.y + h * d[1], r.z + h * d[2]);
                    }
                    value(&b)
                };
                let (plus, minus) = (moved(step), moved(-step));
                for ((a, p), m) in got
                    .as_slice()
                    .iter()
                    .zip(plus.as_slice())
                    .zip(minus.as_slice())
                {
                    let fd = (p - m) / (2. * step);
                    assert!((a.derivative - fd).abs() < 2e-8, "{} vs {fd}", a.derivative);
                }
            }
        }
    }
}

#[test]
fn translation_is_overlap_times_direction_and_thread_bits_are_stable() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture(true);
    let d = [0.2, -0.3, 0.4];
    let response = assemble(&ctx, &mol, &basis, &[d; 2]).unwrap();
    let s = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    for (axis, direction) in response.axes.iter().zip(d) {
        for (a, s) in axis.as_slice().iter().zip(s.as_slice()) {
            assert!((a.derivative - direction * s).abs() < 2e-12);
        }
    }
    let bits = |p: &Position<'_>| {
        p.axes
            .iter()
            .flat_map(|m| {
                m.as_slice()
                    .iter()
                    .flat_map(|v| [v.value.to_bits(), v.derivative.to_bits()])
            })
            .collect::<Vec<_>>()
    };
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| assemble(&ctx, &mol, &basis, &[d; 2]).unwrap());
        assert_eq!(bits(&got), bits(&response));
    }
    let zero = assemble(&ctx, &mol, &basis, &[[0.; 3]; 2]).unwrap();
    assert!(
        zero.axes
            .iter()
            .flat_map(Matrix::as_slice)
            .all(|x| x.derivative == 0.)
    );
}

#[test]
fn position_admission_retention_seed_domain_and_cancellation_checks() {
    let (mol, basis) = fixture(false);
    let direction = [[0.; 3]; 2];
    let short = Ctx::new().with_memory_limit(OUTPUT_BYTES + WORKSPACE_BYTES - 1);
    assert_eq!(
        assemble(&short, &mol, &basis, &direction)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(OUTPUT_BYTES + WORKSPACE_BYTES);
    let result = assemble(&ctx, &mol, &basis, &direction).unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    for seeds in [vec![], vec![[f64::NAN; 3]; 2], vec![[f64::MAX; 3]; 2]] {
        assert!(assemble(&ctx, &mol, &basis, &seeds).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut bad = basis.clone();
    bad.shells[0].atom = 99;
    assert!(assemble(&ctx, &mol, &bad, &direction).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        assemble(&ctx, &mol, &basis, &direction).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
