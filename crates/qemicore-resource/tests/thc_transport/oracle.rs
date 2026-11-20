use qemicore_common::ctx::Ctx;
use qemicore_resource::{
    encoding::{self, BlockEncoding, Inputs, PrecisionSettings, TensorHypercontraction},
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

pub(super) fn close(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < 1e-11, "{a} != {b}");
    }
}

pub(super) fn congruence(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut result = Matrix::zeros(c.cols(), c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut sum = 0.0;
            for p in 0..c.rows() {
                for q in 0..c.rows() {
                    sum += c.get(p, i) * w.get(p, q) * c.get(q, j);
                }
            }
            result.set(i, j, sum);
        }
    }
    result
}

pub(super) fn contractions(factors: &[Matrix<f64>], p: &Matrix<f64>) -> (Matrix<f64>, Matrix<f64>) {
    let n = p.rows();
    let mut j = Matrix::zeros(n, n);
    let mut k = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            for r in 0..n {
                for s in 0..n {
                    for w in factors {
                        j.set(a, b, j.get(a, b) + w.get(a, b) * w.get(r, s) * p.get(s, r));
                        k.set(a, b, k.get(a, b) + w.get(a, r) * w.get(s, b) * p.get(r, s));
                    }
                }
            }
        }
    }
    (j, k)
}

fn integrals(factors: &[Matrix<f64>]) -> Vec<f64> {
    let n = factors[0].rows();
    let mut result = vec![0.0; n.pow(4)];
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                for d in 0..n {
                    for w in factors {
                        result[((a * n + b) * n + c) * n + d] += w.get(a, b) * w.get(c, d);
                    }
                }
            }
        }
    }
    result
}

fn operator(h: &Matrix<f64>, v: &[f64]) -> Matrix<f64> {
    qemicore_ops::jordan_wigner::hamiltonian(h, v)
        .unwrap()
        .to_matrix()
        .unwrap()
}

fn centered(h: &Matrix<f64>) -> Matrix<f64> {
    let trace: f64 = (0..h.rows()).map(|i| h.get(i, i)).sum();
    operator(h, &vec![0.0; h.rows().pow(4)])
        .axpy(-trace, &Matrix::identity(1 << (2 * h.rows())))
        .unwrap()
}

pub(super) fn encoding(
    ctx: &Ctx,
    h: &Matrix<f64>,
    view: &thc::transport::Transformed<'_, '_>,
    factors: &[Matrix<f64>],
) {
    let settings = PrecisionSettings::default();
    let analysis = encoding::thc::analyze_transformed(ctx, h, view, 0.001, settings).unwrap();
    let v = integrals(factors);
    let corrected = encoding::corrected_one_body(h, &v).unwrap();
    close(&analysis.corrected_one_body, &corrected);
    let n = h.rows();
    let rank = view.leaves().cols();
    let leaves: Vec<_> = (0..rank)
        .map(|mu| {
            let x = view.leaves().column(mu);
            let mut outer = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    outer.set(i, j, x[i] * x[j]);
                }
            }
            centered(&outer)
        })
        .collect();
    let mut block = centered(&corrected);
    for mu in 0..rank {
        for nu in 0..rank {
            block = block
                .axpy(
                    0.5 * view.core().get(mu, nu),
                    &leaves[mu].matmul(&leaves[nu]).unwrap(),
                )
                .unwrap();
        }
    }
    let restored = block
        .axpy(analysis.electronic_offset, &Matrix::identity(block.rows()))
        .unwrap();
    close(&restored, &operator(h, &v));
    let (spectrum, _) = eigh(ctx, &block).unwrap();
    assert!(
        spectrum
            .iter()
            .all(|e| e.abs() <= analysis.lambda.total() + 1e-11)
    );
    let expected_cost = TensorHypercontraction {
        rank,
        rotation_bits: settings.rotation_bits,
    }
    .cost(&Inputs {
        spin_orbitals: 2 * n,
        lambda: analysis.lambda.total(),
        precision: 0.001,
        coefficient_bits: settings.coefficient_bits,
    })
    .unwrap();
    assert_eq!(analysis.cost, expected_cost);
}
