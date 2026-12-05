use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, direct::Direct, engine::Screening};
use qemicore_basis::BasisSet;
use qemicore_mol::{Atom, Molecule, Point};

fn fixture(threshold: f64) -> (Repulsion, BasisSet, Matrix<f64>, Matrix<f64>) {
    let molecule = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.3, 0.1, 4.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("6-31G", &molecule).unwrap();
    let n = basis.n_functions();
    let mut p = Matrix::square(n);
    let mut d = Matrix::square(n);
    for i in 0..n {
        p.set(i, i, 1.0 / (i + 1) as f64);
        for j in 0..n {
            d.set(i, j, ((i + j + 1) as f64).sin() * 0.3);
        }
    }
    let eri = Repulsion::Direct(Direct::new(&Ctx::new(), &basis, Screening { threshold }).unwrap());
    (eri, basis, p, d)
}

fn scaled(m: &Matrix<f64>, factor: f64) -> Matrix<f64> {
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice().iter().map(|v| v * factor).collect(),
    )
    .unwrap()
}

fn near(a: &Matrix<f64>, b: &Matrix<f64>, gate: f64) {
    let error = a.axpy(-1.0, b).unwrap().max_abs();
    assert!(error < gate, "error {error:.6e}, gate {gate:.6e}");
}

#[test]
fn fixed_screening_is_linear_at_tiny_amplitudes_and_matches_fresh_build_derivatives() {
    let ctx = Ctx::new();
    let (eri, basis, p, d) = fixture(0.1);
    let map = eri.linearized(&ctx, &[&p]).unwrap();
    assert_eq!(map.screening_density_scale(), Some(1.0));
    let (j, k) = map.build_jk(&ctx, &d).unwrap();
    assert!(j.max_abs() > 0.01 && k.max_abs() > 0.01);
    let dense = MdEngine::new()
        .eri_dense(
            &ctx,
            &basis,
            Screening { threshold: 0.0 },
            Derivative::Value,
        )
        .unwrap();
    let full = Repulsion::Dense(dense).build_jk(&ctx, &d).unwrap();
    assert!(
        full.0.axpy(-1.0, &j).unwrap().max_abs() > 1e-6,
        "fixture must actually screen quartets"
    );
    for scale in [1e-18, -1e-18, 2.0, -0.4] {
        let (js, ks) = map.build_jk(&ctx, &scaled(&d, scale)).unwrap();
        near(&scaled(&js, 1.0 / scale), &j, 2e-13);
        near(&scaled(&ks, 1.0 / scale), &k, 2e-13);
    }
    let tiny = eri.build_jk(&ctx, &scaled(&d, 1e-18)).unwrap();
    assert_eq!(
        tiny.0.max_abs().to_bits(),
        0.0_f64.to_bits(),
        "ordinary direct screening is unchanged"
    );
    for step in [2e-4, 1e-4] {
        let plus = eri.build_jk(&ctx, &p.axpy(step, &d).unwrap()).unwrap();
        let minus = eri.build_jk(&ctx, &p.axpy(-step, &d).unwrap()).unwrap();
        near(
            &scaled(&plus.0.axpy(-1.0, &minus.0).unwrap(), 0.5 / step),
            &j,
            2e-10,
        );
        near(
            &scaled(&plus.1.axpy(-1.0, &minus.1).unwrap(), 0.5 / step),
            &k,
            2e-10,
        );
    }
    let (jp, kp) = map.build_jk(&ctx, &p).unwrap();
    let original = eri.build_jk(&ctx, &p).unwrap();
    assert_eq!(jp.as_slice(), original.0.as_slice());
    assert_eq!(kp.as_slice(), original.1.as_slice());
    let sum = map.build_jk(&ctx, &p.axpy(1.0, &d).unwrap()).unwrap();
    near(&sum.0, &jp.axpy(1.0, &j).unwrap(), 2e-13);
    near(&sum.1, &kp.axpy(1.0, &k).unwrap(), 2e-13);
}

#[test]
fn both_spin_channels_share_the_reference_mask_and_thread_bits() {
    let ctx = Ctx::new();
    let (eri, _, p, d) = fixture(0.1);
    let beta = scaled(&p, 0.01);
    let db = scaled(&d, -0.3);
    let map = eri.linearized(&ctx, &[&p, &beta]).unwrap();
    let base = map.build_jk_pair(&ctx, &d, &db).unwrap();
    let single = map.build_jk(&ctx, &db).unwrap();
    assert_eq!(base.2.as_slice(), single.0.as_slice());
    assert_eq!(base.3.as_slice(), single.1.as_slice());
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| map.build_jk_pair(&ctx, &d, &db).unwrap());
        for (a, b) in [
            (&got.0, &base.0),
            (&got.1, &base.1),
            (&got.2, &base.2),
            (&got.3, &base.3),
        ] {
            assert_eq!(
                a.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    for step in [2e-4, 1e-4] {
        let plus = eri
            .build_jk_pair(
                &ctx,
                &p.axpy(step, &d).unwrap(),
                &beta.axpy(step, &db).unwrap(),
            )
            .unwrap();
        let minus = eri
            .build_jk_pair(
                &ctx,
                &p.axpy(-step, &d).unwrap(),
                &beta.axpy(-step, &db).unwrap(),
            )
            .unwrap();
        for (a, b, expected) in [
            (&plus.0, &minus.0, &base.0),
            (&plus.1, &minus.1, &base.1),
            (&plus.2, &minus.2, &base.2),
            (&plus.3, &minus.3, &base.3),
        ] {
            near(
                &scaled(&a.axpy(-1.0, b).unwrap(), 0.5 / step),
                expected,
                2e-10,
            );
        }
    }
    let zero = Matrix::square(p.rows());
    assert_eq!(
        map.build_g(&ctx, &zero).unwrap().max_abs().to_bits(),
        0.0_f64.to_bits()
    );
    near(&map.build_j(&ctx, &d).unwrap(), &base.0, 2e-13);
    let general = Matrix::from_col_major(
        p.rows(),
        p.rows(),
        (0..p.rows() * p.rows()).map(|i| (i as f64).cos()).collect(),
    )
    .unwrap();
    let k = map.build_exchange_general(&ctx, &general).unwrap();
    near(
        &scaled(
            &map.build_exchange_general(&ctx, &scaled(&general, 1e-18))
                .unwrap(),
            1e18,
        ),
        &k,
        2e-13,
    );
}

#[test]
fn linearization_refuses_invalid_references_directions_and_cancellation() {
    let ctx = Ctx::new();
    let (eri, _, p, _) = fixture(0.1);
    assert!(eri.linearized(&ctx, &[]).is_err());
    assert!(eri.linearized(&ctx, &[&Matrix::square(1)]).is_err());
    for threshold in [f64::NAN, f64::INFINITY, -0.1] {
        let (bad, _, _, _) = fixture(threshold);
        assert!(bad.linearized(&ctx, &[&p]).is_err());
    }
    for value in [f64::NAN, f64::INFINITY, 0.1] {
        let mut bad = p.clone();
        bad.set(0, 1, value);
        assert!(eri.linearized(&ctx, &[&bad]).is_err());
        assert!(
            eri.linearized(&ctx, &[&p])
                .unwrap()
                .build_jk(&ctx, &bad)
                .is_err()
        );
    }
    let map = eri.linearized(&ctx, &[&p]).unwrap();
    ctx.cancel_token().cancel();
    assert_eq!(eri.linearized(&ctx, &[&p]).unwrap_err().code(), "CANCELLED");
    assert_eq!(map.build_jk(&ctx, &p).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn dense_and_fitted_maps_match_their_integrals_at_tiny_scales_and_preserve_admission() {
    let ctx = Ctx::new();
    let (_, basis, p, d) = fixture(0.0);
    let dense = Repulsion::Dense(
        MdEngine::new()
            .eri_dense(
                &ctx,
                &basis,
                Screening { threshold: 0.0 },
                Derivative::Value,
            )
            .unwrap(),
    );
    let n = p.rows();
    let fitted = Repulsion::Fitted(crate::df::Fitted {
        nbf: n,
        naux: 1,
        naux_offered: 1,
        b: (0..n * n)
            .map(|i| ((i / n + i % n + 1) as f64).cos())
            .collect(),
    });
    for eri in [dense, fitted] {
        let map = eri.linearized(&ctx, &[&p]).unwrap();
        assert_eq!(map.screening_density_scale(), None);
        // Independent full-index contraction of the very same interaction,
        // not the density-eigenvector implementation used by ordinary RI SCF.
        let oracle = match &eri {
            Repulsion::Fitted(f) => {
                let mut values = vec![0.0; n.pow(4)];
                for i in 0..n {
                    for j in 0..n {
                        for k in 0..n {
                            for l in 0..n {
                                values[crate::eri_index(n, i, j, k, l)] = f.integral(i, j, k, l);
                            }
                        }
                    }
                }
                Repulsion::Dense(values)
            }
            _ => eri.clone(),
        };
        let expected = oracle.build_jk_pair(&ctx, &p, &d).unwrap();
        let got = map.build_jk_pair(&ctx, &p, &d).unwrap();
        let tiny = map.build_jk(&ctx, &scaled(&d, 1e-18)).unwrap();
        near(&scaled(&tiny.0, 1e18), &got.2, 2e-13);
        near(&scaled(&tiny.1, 1e18), &got.3, 2e-13);
        for (a, b) in [
            (&got.0, &expected.0),
            (&got.1, &expected.1),
            (&got.2, &expected.2),
            (&got.3, &expected.3),
        ] {
            if matches!(&eri, Repulsion::Dense(_)) {
                assert_eq!(a.as_slice(), b.as_slice());
            } else {
                near(a, b, 2e-13);
            }
        }
        near(
            &map.build_g(&ctx, &p).unwrap(),
            &oracle.build_g(&ctx, &p).unwrap(),
            2e-13,
        );
        assert_eq!(
            map.build_j(&ctx, &p).unwrap().as_slice(),
            eri.build_j(&ctx, &p).unwrap().as_slice()
        );
        let bytes = (2 * n * n * 8) as u64;
        let exact = Ctx::new().with_memory_limit(bytes);
        map.build_jk(&exact, &p).unwrap();
        assert_eq!(exact.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert!(matches!(
            map.build_jk(&short, &p),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(short.memory().used(), 0);
    }
}

fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>, what: &str) {
    assert_eq!(
        a.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{what}"
    );
}

/// A batch of arbitrary densities through the integral-direct interaction:
/// each density's `J` and `K` are what it gets alone, bit for bit, whatever
/// its companions, however many passes the budget cuts the batch into and
/// whatever the thread count. `J` is that of the density's symmetric part
/// and `K` the general exchange map; a matrix that is not asked for is zero.
/// The stored interaction has no traversal to share and declines.
#[test]
fn a_batch_of_general_densities_is_each_density_alone_bit_for_bit() {
    let ctx = Ctx::new();
    let (eri, basis, p, _) = fixture(1e-12);
    let map = eri.linearized(&ctx, &[&p]).unwrap();
    let n = basis.n_functions();
    // Eleven densities of no symmetry: more than one pass digests.
    let densities: Vec<Matrix<f64>> = (0..11)
        .map(|seed| {
            let mut m = Matrix::square(n);
            for i in 0..n {
                for j in 0..n {
                    m.set(i, j, ((i * 7 + j * 3 + seed) as f64 * 0.37).sin());
                }
            }
            m
        })
        .collect();
    let all: Vec<&Matrix<f64>> = densities.iter().collect();
    let batch = map
        .build_general_many(&ctx, &all, true, true)
        .unwrap()
        .expect("the direct interaction batches");
    assert_eq!(batch.len(), densities.len());
    for (density, (j, k)) in densities.iter().zip(&batch) {
        let (j_alone, k_alone) = map
            .build_general_many(&ctx, &[density], true, true)
            .unwrap()
            .expect("batches")
            .pop()
            .unwrap();
        same_bits(j, &j_alone, "J alone");
        same_bits(k, &k_alone, "K alone");
        assert!(density.axpy(-1.0, &density.transpose()).unwrap().max_abs() > 0.1);
        let symmetric = scaled(&density.axpy(1.0, &density.transpose()).unwrap(), 0.5);
        near(j, &map.build_j(&ctx, &symmetric).unwrap(), 1e-12);
        same_bits(
            k,
            &map.build_exchange_general(&ctx, density).unwrap(),
            "the general exchange map",
        );
    }

    // One matrix of the two: the other is zero, the wanted one unchanged.
    let exchange_only = map
        .build_general_many(&ctx, &all[..3], false, true)
        .unwrap()
        .expect("batches");
    let coulomb_only = map
        .build_general_many(&ctx, &all[..3], true, false)
        .unwrap()
        .expect("batches");
    for index in 0..3 {
        assert_eq!(
            exchange_only[index].0.max_abs().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(coulomb_only[index].1.max_abs().to_bits(), 0.0_f64.to_bits());
        same_bits(&exchange_only[index].1, &batch[index].1, "K without J");
        same_bits(&coulomb_only[index].0, &batch[index].0, "J without K");
    }

    // A budget one byte short of two densities a pass: eleven passes, the
    // same bits. And one thread or three.
    let Repulsion::Direct(direct) = &eri else {
        panic!("a direct fixture");
    };
    let tight = Ctx::new().with_memory_limit(direct.build_bytes(2) - 1);
    let cut = map
        .build_general_many(&tight, &all, true, true)
        .unwrap()
        .expect("batches");
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let pooled = pool
            .install(|| map.build_general_many(&ctx, &all, true, true))
            .unwrap()
            .expect("batches");
        for ((whole, one), other) in batch.iter().zip(&cut).zip(&pooled) {
            same_bits(&whole.0, &one.0, "J in one-density passes");
            same_bits(&whole.1, &one.1, "K in one-density passes");
            same_bits(&whole.0, &other.0, "J on another thread count");
            same_bits(&whole.1, &other.1, "K on another thread count");
        }
    }

    let dense = MdEngine::new()
        .eri_dense(
            &ctx,
            &basis,
            Screening { threshold: 0.0 },
            Derivative::Value,
        )
        .unwrap();
    let stored = Repulsion::Dense(dense);
    let stored_map = stored.linearized(&ctx, &[&p]).unwrap();
    assert!(
        stored_map
            .build_general_many(&ctx, &all, true, true)
            .unwrap()
            .is_none()
    );
}
