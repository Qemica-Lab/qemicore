//! Every Fock-space matrix entry, including core/nuclear/amplification constants.
use super::{Ctx, Matrix, ThcMatrices, close};
use qemicore_common::schema::result::ResourceInfo;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_resource::encoding;

fn operator(one: &Matrix<f64>, two: &[f64]) -> Matrix<f64> {
    qemicore_ops::jordan_wigner::hamiltonian(one, two)
        .unwrap()
        .to_matrix()
        .unwrap()
}

fn centered(one: &Matrix<f64>) -> Matrix<f64> {
    let trace: f64 = (0..one.rows()).map(|i| one.get(i, i)).sum();
    operator(one, &vec![0.0; one.rows().pow(4)])
        .axpy(-trace, &Matrix::identity(1 << (2 * one.rows())))
        .unwrap()
}

pub(super) fn verify(
    ctx: &Ctx,
    report: &ResourceInfo,
    projected: &ActiveHamiltonian,
    coefficients: &Matrix<f64>,
    source: &[Matrix<f64>],
    thc: ThcMatrices<'_>,
    nuclear: f64,
) {
    // Window/natural fixtures select two orbitals. Larger adaptive selections
    // retain the dense-tensor/scalar oracle without exponential Fock storage.
    if coefficients.cols() > 3 {
        return;
    }
    let vectors: Vec<_> = source
        .iter()
        .map(|w| super::resource_oracle::congruence(w, coefficients))
        .collect();
    let identity = Matrix::identity(1 << (2 * coefficients.cols()));
    let expected = operator(&projected.one_body, &projected.two_body)
        .axpy(projected.core_energy + nuclear, &identity)
        .unwrap();
    let corrected = encoding::corrected_one_body(&projected.one_body, &projected.two_body).unwrap();
    for row in &report.encodings {
        if super::allocation_oracle::selected(report, &row.encoding) {
            continue;
        }
        let mut block = centered(&corrected);
        let amplification = if row.encoding == "tensor-hypercontraction" {
            let frame = thc.unwrap();
            let (x, z) = (frame.fit.leaves(), frame.fit.core());
            let leaves = leaves(&frame.map(coefficients), x);
            for mu in 0..leaves.len() {
                for nu in 0..leaves.len() {
                    block = block
                        .axpy(
                            0.5 * z.get(mu, nu),
                            &leaves[mu].matmul(&leaves[nu]).unwrap(),
                        )
                        .unwrap();
                }
            }
            0.0
        } else {
            let mut shift = 0.0;
            for w in &vectors {
                let centered = centered(w);
                block = block
                    .axpy(0.5, &centered.matmul(&centered).unwrap())
                    .unwrap();
                let norm = if row.encoding == "single-factorization" {
                    w.as_slice().iter().map(|v| v.abs()).sum::<f64>()
                } else {
                    qemicore_tensor::linalg::eigh(ctx, w)
                        .unwrap()
                        .0
                        .iter()
                        .map(|v| v.abs())
                        .sum()
                };
                shift += 0.25 * norm * norm;
            }
            shift
        };
        let offset = row.energy_offset.as_ref().unwrap();
        close(offset.amplification, amplification, 1e-10);
        let restored = block.axpy(offset.total - amplification, &identity).unwrap();
        for (&a, &b) in restored.as_slice().iter().zip(expected.as_slice()) {
            close(a, b, 1e-10);
        }
    }
}

fn leaves(coefficients: &Matrix<f64>, source: &Matrix<f64>) -> Vec<Matrix<f64>> {
    (0..source.cols())
        .map(|mu| {
            let mut x = vec![0.0; coefficients.cols()];
            for (i, value) in x.iter_mut().enumerate() {
                for p in 0..coefficients.rows() {
                    *value += coefficients.get(p, i) * source.get(p, mu);
                }
            }
            let mut outer = Matrix::square(x.len());
            for i in 0..x.len() {
                for j in 0..x.len() {
                    outer.set(i, j, x[i] * x[j]);
                }
            }
            centered(&outer)
        })
        .collect()
}
