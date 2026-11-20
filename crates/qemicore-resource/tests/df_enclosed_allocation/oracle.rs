//! Independent point full-Fock witness, not the interval proof.
use super::*;
use qemicore_resource::encoding::{df_precision, givens};
use qemicore_tensor::linalg::eigh;

pub(super) fn reference(h: &Matrix<f64>, f: &[Matrix<f64>], scalar: f64) -> Matrix<f64> {
    let n = h.rows();
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g[((p * n + q) * n + r) * n + s] =
                        f.iter().map(|v| v.get(p, q) * v.get(r, s)).sum();
                }
            }
        }
    }
    qemicore_ops::jordan_wigner::hamiltonian(h, &g)
        .unwrap()
        .to_matrix()
        .unwrap()
        .axpy(scalar, &Matrix::identity(1 << (2 * n)))
        .unwrap()
}
fn failure(p: uniform::Prepared) -> f64 {
    let c = p.control();
    let Some(num) = c.numerator else {
        return 0.;
    };
    let r = c.valid_states as f64 / (1_u64 << c.index_bits) as f64;
    let theta = std::f64::consts::TAU * num as f64 / (1_u128 << c.angle_bits) as f64;
    (1. - r) * (1. - 4. * r * theta.cos().powi(2)).powi(2)
}
pub(super) fn encoded(ctx: &Ctx, t: &Matrix<f64>, f: &[Matrix<f64>], c: &Candidate) -> Matrix<f64> {
    let s = c.settings;
    let spectral = DoubleFactorized::from_vectors(ctx, f, s.threshold).unwrap();
    let a = df_precision::analyze(ctx, t, spectral.summary(), s.coefficient_bits).unwrap();
    let n = t.rows();
    let id = Matrix::identity(1 << (2 * n));
    let mut result = Matrix::square(id.rows());
    let (values, vectors) = eigh(ctx, t).unwrap();
    for (label, (values, vectors)) in std::iter::once((&values, &vectors))
        .chain(
            spectral
                .summary()
                .eigenvalues
                .iter()
                .zip(spectral.rotations()),
        )
        .enumerate()
    {
        let Some(row) = a.root_labels.iter().position(|&i| i == label) else {
            continue;
        };
        let branch = df_precision::prepare_branch(ctx, values, s.coefficient_bits).unwrap();
        let mut b = Matrix::square(n);
        let mut trace = 0.;
        if let Some(table) = branch.table {
            for (i, value) in values.iter().enumerate() {
                let coefficient =
                    value.signum() * table.counts()[i] as f64 / table.denominator() as f64;
                trace += coefficient;
                let v: Vec<_> = (0..n).map(|p| vectors.get(p, i)).collect();
                let p = givens::prepare(ctx, &v, s.rotation_bits).unwrap();
                let mut v = vec![0.; n];
                v[0] = 1.;
                for (j, r) in p.rotations().iter().enumerate() {
                    let theta = std::f64::consts::TAU * r.numerator as f64
                        / (1_u128 << s.rotation_bits) as f64;
                    v[j + 1] = v[j] * theta.sin();
                    v[j] *= theta.cos();
                }
                for p in 0..n {
                    for q in 0..n {
                        b.set(p, q, b.get(p, q) + coefficient * v[p] * v[q]);
                    }
                }
            }
        }
        let mut op = qemicore_ops::jordan_wigner::hamiltonian(&b, &vec![0.; n.pow(4)])
            .unwrap()
            .to_matrix()
            .unwrap()
            .axpy(-trace, &id)
            .unwrap();
        if let Some(p) = &c.preparation {
            let f = failure(p.branches[row].preparation);
            op = scaled(&op, 1. - f).axpy(f, &id).unwrap();
        }
        if label != 0 {
            op = scaled(&op.matmul(&op).unwrap(), 2.).axpy(-1., &id).unwrap();
        }
        result = result
            .axpy(
                a.root.counts()[row] as f64 / a.root.denominator() as f64,
                &op,
            )
            .unwrap();
    }
    if let Some(p) = &c.preparation {
        let f = failure(p.root);
        result = scaled(&result, 1. - f).axpy(f, &id).unwrap();
    }
    scaled(&result, a.lambda.as_hartree())
        .axpy(c.restored_total_ha, &id)
        .unwrap()
}
