use super::super::tests::{hamiltonian, shift, system};
use super::*;
use qemicore_basis::BasisSet;

#[test]
fn molecular_mixed_point_and_gaussian_match_curved_first_response_differences() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let a = [[0.1, -0.3, 0.2], [-0.2, 0.4, -0.1]];
    let b = [[-0.2, 0.1, 0.3], [0.3, -0.1, 0.2]];
    let ab = [[0.2, 0.1, -0.1], [-0.1, 0.2, 0.3]];
    for model in [
        NuclearModel::Point,
        NuclearModel::Gaussian(
            crate::relativistic::x2c::GaussianNuclei::from_rms_radii(&[
                qemicore_common::units::Length::bohr(0.1),
                qemicore_common::units::Length::bohr(0.2),
            ])
            .unwrap(),
        ),
    ] {
        let h = hamiltonian(&ctx, &mol, &basis, &model);
        let r = Molecular::new(&ctx, &mol, &h).unwrap();
        let got = r.mixed(&ctx, &a, &b, &ab).unwrap();
        assert_eq!(channel(&got.hcore, 0), h.hcore);
        for step in [2e-4, 1e-4] {
            let (mp, bp) = shift(&mol, &basis, &b, step);
            let (mm, bm) = shift(&mol, &basis, &b, -step);
            let hp = hamiltonian(&ctx, &mp, &bp, &model);
            let hm = hamiltonian(&ctx, &mm, &bm, &model);
            let rp = Molecular::new(&ctx, &mp, &hp).unwrap();
            let rm = Molecular::new(&ctx, &mm, &hm).unwrap();
            let ap: [[_; 3]; 2] =
                std::array::from_fn(|i| std::array::from_fn(|k| a[i][k] + step * ab[i][k]));
            let am: [[_; 3]; 2] =
                std::array::from_fn(|i| std::array::from_fn(|k| a[i][k] - step * ab[i][k]));
            let p = rp.directional(&ctx, &ap).unwrap();
            let m = rm.directional(&ctx, &am).unwrap();
            for (g, p, m) in [
                (&got.hcore, &p.hcore, &m.hcore),
                (&got.overlap, &p.overlap, &m.overlap),
            ] {
                for i in 0..g.rows() {
                    for j in 0..g.cols() {
                        let fd = (p.get(i, j).derivative - m.get(i, j).derivative) / (2. * step);
                        assert!((g.get(i, j).derivative.derivative - fd).abs() < 5e-6);
                    }
                }
            }
            for (g, p, m) in [
                (&got.large_component, &p.large_component, &m.large_component),
                (&got.small_component, &p.small_component, &m.small_component),
            ] {
                for i in 0..g.rows() {
                    for j in 0..g.cols() {
                        let fd = (p.get(i, j) - m.get(i, j)) / (2. * step);
                        assert!((g.get(i, j).derivative.derivative - fd).abs() < 5e-6);
                    }
                }
            }
            assert!(
                (got.nuclear.derivative.derivative
                    - (p.nuclear.derivative - m.nuclear.derivative) / (2. * step))
                    .abs()
                    < 1e-7
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn contracted_cartesian_pure_d_mixed_response_and_first_channels_agree() {
    let ctx = Ctx::new();
    let (mol, original) = system();
    let a = [[0.1, -0.3, 0.2], [-0.2, 0.4, -0.1]];
    let b = [[-0.2, 0.1, 0.3], [0.3, -0.1, 0.2]];
    for pure in [false, true] {
        for finite in [false, true] {
            let mut basis = original.clone();
            let mut shell = qemicore_basis::Shell::new(
                2,
                vec![0.7, 1.9],
                &[0.8, -0.15],
                mol.atoms[0].position,
                0,
            )
            .unwrap();
            shell.pure = pure;
            basis.shells.push(shell);
            let model = if finite {
                NuclearModel::Gaussian(
                    crate::relativistic::x2c::GaussianNuclei::from_rms_radii(&[
                        qemicore_common::units::Length::bohr(0.1),
                        qemicore_common::units::Length::bohr(0.2),
                    ])
                    .unwrap(),
                )
            } else {
                NuclearModel::Point
            };
            let h = hamiltonian(&ctx, &mol, &basis, &model);
            let r = Molecular::new(&ctx, &mol, &h).unwrap();
            let got = r.mixed(&ctx, &a, &b, &[[0.; 3]; 2]).unwrap();
            for (k, seed) in [(1, a), (2, b)] {
                let d = r.directional(&ctx, &seed).unwrap();
                for (g, d) in [(&got.hcore, &d.hcore), (&got.overlap, &d.overlap)] {
                    for i in 0..g.rows() {
                        for j in 0..g.cols() {
                            assert_eq!(
                                channel(g, k).get(i, j).to_bits(),
                                d.get(i, j).derivative.to_bits()
                            );
                        }
                    }
                }
            }
            let swapped = r.mixed(&ctx, &b, &a, &[[0.; 3]; 2]).unwrap();
            assert!(
                channel(&got.hcore, 3)
                    .axpy(-1., &channel(&swapped.hcore, 3))
                    .unwrap()
                    .max_abs()
                    < 1e-8
            );
            for step in [2e-4, 1e-4] {
                let (mp, bp) = shift(&mol, &basis, &b, step);
                let (mm, bm) = shift(&mol, &basis, &b, -step);
                let hp = hamiltonian(&ctx, &mp, &bp, &model);
                let hm = hamiltonian(&ctx, &mm, &bm, &model);
                let rp = Molecular::new(&ctx, &mp, &hp).unwrap();
                let rm = Molecular::new(&ctx, &mm, &hm).unwrap();
                let p = rp.directional(&ctx, &a).unwrap();
                let m = rm.directional(&ctx, &a).unwrap();
                for (g, p, m) in [
                    (&got.hcore, &p.hcore, &m.hcore),
                    (&got.overlap, &p.overlap, &m.overlap),
                ] {
                    for i in 0..g.rows() {
                        for j in 0..g.cols() {
                            let fd =
                                (p.get(i, j).derivative - m.get(i, j).derivative) / (2. * step);
                            assert!(
                                (g.get(i, j).derivative.derivative - fd).abs() < 5e-6,
                                "pure={pure} finite={finite} ({i},{j})"
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn molecular_translation_and_mixed_seed_only_obey_the_chain_rule() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = hamiltonian(&ctx, &mol, &basis, &NuclearModel::Point);
    let r = Molecular::new(&ctx, &mol, &h).unwrap();
    let a = [[0.1, -0.3, 0.2], [-0.2, 0.4, -0.1]];
    let zero = [[0.; 3]; 2];
    let translated = r.mixed(&ctx, &[[0.2, -0.3, 0.4]; 2], &a, &zero).unwrap();
    for m in [
        &translated.hcore,
        &translated.overlap,
        &translated.large_component,
        &translated.small_component,
    ] {
        assert!(channel(m, 3).max_abs() < 1e-8);
    }
    assert!(translated.nuclear.derivative.derivative.abs() < 1e-12);
    let curved = r.mixed(&ctx, &zero, &zero, &a).unwrap();
    let first = r.directional(&ctx, &a).unwrap();
    for i in 0..curved.hcore.rows() {
        for j in 0..curved.hcore.cols() {
            assert!(
                (curved.hcore.get(i, j).derivative.derivative - first.hcore.get(i, j).derivative)
                    .abs()
                    < 1e-10
            );
        }
    }
}

#[test]
fn molecular_rotations_seed_scaling_and_reversal_preserve_mixed_response() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = hamiltonian(&ctx, &mol, &basis, &NuclearModel::Point);
    let r = Molecular::new(&ctx, &mol, &h).unwrap();
    let a = [[0.1, -0.3, 0.2], [-0.2, 0.4, -0.1]];
    let b = [[-0.2, 0.1, 0.3], [0.3, -0.1, 0.2]];
    let zero = [[0.; 3]; 2];
    let got = r.mixed(&ctx, &a, &b, &zero).unwrap();
    let scaled = r
        .mixed(
            &ctx,
            &a.map(|x| x.map(|x| 2. * x)),
            &b.map(|x| x.map(|x| -3. * x)),
            &zero,
        )
        .unwrap();
    let rotate = |[x, y, z]: [f64; 3]| [-y, x, z];
    let mut rotated = mol.clone();
    for atom in &mut rotated.atoms {
        let [x, y, z] = rotate([atom.position.x, atom.position.y, atom.position.z]);
        atom.position = qemicore_mol::Point::bohr(x, y, z);
    }
    let rotated_basis = BasisSet::build("STO-3G", &rotated).unwrap();
    let rotated_h = hamiltonian(&ctx, &rotated, &rotated_basis, &NuclearModel::Point);
    let rotated_r = Molecular::new(&ctx, &rotated, &rotated_h).unwrap();
    let rotated_g = rotated_r
        .mixed(&ctx, &a.map(rotate), &b.map(rotate), &zero)
        .unwrap();
    let swapped = r.mixed(&ctx, &b, &a, &zero).unwrap();
    for (g, s, t, u) in [
        (&got.hcore, &scaled.hcore, &rotated_g.hcore, &swapped.hcore),
        (
            &got.overlap,
            &scaled.overlap,
            &rotated_g.overlap,
            &swapped.overlap,
        ),
        (
            &got.large_component,
            &scaled.large_component,
            &rotated_g.large_component,
            &swapped.large_component,
        ),
        (
            &got.small_component,
            &scaled.small_component,
            &rotated_g.small_component,
            &swapped.small_component,
        ),
    ] {
        assert!(channel(s, 3).axpy(6., &channel(g, 3)).unwrap().max_abs() < 1e-8);
        assert!(channel(t, 3).axpy(-1., &channel(g, 3)).unwrap().max_abs() < 1e-8);
        assert!(channel(u, 3).axpy(-1., &channel(g, 3)).unwrap().max_abs() < 1e-8);
    }
    assert!(
        (rotated_g.nuclear.derivative.derivative - got.nuclear.derivative.derivative).abs() < 1e-12
    );
}

#[test]
fn mixed_molecular_storage_seed_refusals_and_live_stage_cancellation_are_atomic() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        stage: &'static str,
        leave: bool,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.stage)
                && if self.leave {
                    matches!(p.detail, Detail::Leave { .. })
                } else {
                    matches!(p.detail, Detail::Enter)
                }
            {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = hamiltonian(&ctx, &mol, &basis, &NuclearModel::Point);
    let r = Molecular::new(&ctx, &mol, &h).unwrap();
    let zero = [[0.; 3]; 2];
    let low = Ctx::new().with_memory_limit(MOLECULAR_MIXED_BYTES - 1);
    assert_eq!(
        r.mixed(&low, &zero, &zero, &zero).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let root = Ctx::new().with_memory_limit(MOLECULAR_MIXED_BYTES);
    let work = root.reserve_memory(MOLECULAR_MIXED_BYTES).unwrap();
    let got = r.mixed(&work, &zero, &zero, &zero).unwrap();
    assert_eq!(work.memory().used(), OUTPUT_BYTES);
    assert_eq!(
        r.mixed(&work, &zero, &zero, &zero).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(got);
    assert_eq!(work.memory().used(), 0);
    for seeds in [
        (&zero[..1], &zero[..], &zero[..]),
        (&zero[..], &[[f64::INFINITY; 3]; 2][..], &zero[..]),
        (&zero[..], &zero[..], &[[f64::NAN; 3]; 2][..]),
    ] {
        assert_eq!(
            r.mixed(&work, seeds.0, seeds.1, seeds.2)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    drop(work);
    assert_eq!(root.memory().used(), 0);
    for stage in ["x2c/mixed-response", "x2c/molecular-mixed"] {
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                stage,
                leave,
                fired: AtomicBool::new(false),
            });
            let work = root.with_progress(watch.clone());
            assert_eq!(
                r.mixed(&work, &zero, &zero, &zero).unwrap_err().code(),
                "CANCELLED"
            );
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(work.memory().used(), 0);
        }
    }
}
