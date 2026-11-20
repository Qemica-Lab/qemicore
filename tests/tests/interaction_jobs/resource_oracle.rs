//! Independent target-frame tensor/norm/scalar oracle, never a target-frame fit.
use super::{CalcResult, Ctx, JobSpec, Matrix, ThcMatrices, close, fb};
use qemicore_resource::encoding::{self, BlockEncoding, Inputs};
use qemicore_tensor::linalg::eigh;

pub(super) fn congruence(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut output = Matrix::zeros(c.cols(), c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut value = 0.0;
            for p in 0..c.rows() {
                for q in 0..c.rows() {
                    value += c.get(p, i) * w.get(p, q) * c.get(q, j);
                }
            }
            output.set(i, j, value);
        }
    }
    output
}

pub(super) fn verify(
    ctx: &Ctx,
    document: (
        &JobSpec,
        &CalcResult,
        Option<&qemicore_corr::active::ActiveHamiltonian>,
        Option<&Matrix<f64>>,
    ),
    h: fb::Hamiltonian<'_>,
    c: &Matrix<f64>,
    factors: &[Matrix<f64>],
    thc: ThcMatrices<'_>,
) {
    let (spec, result, projection, allocation_one) = document;
    let report = result.resource.as_ref().unwrap();
    verify_frame(result, h.overlap, c);
    let one = projection.map_or_else(|| congruence(h.core, c), |p| p.one_body.clone());
    let vectors: Vec<_> = factors.iter().map(|w| congruence(w, c)).collect();
    let two = super::reconstruct(&vectors);
    if let Some(projected) = projection {
        for (&a, &b) in two.iter().zip(&projected.two_body) {
            close(a, b, 1e-10);
        }
    }
    let norm = qemicore_resource::hamiltonian::lambda(&one, &two).unwrap();
    close(report.lambda_one_body, norm.one_body, 1e-10);
    close(report.lambda_two_body, norm.two_body, 1e-10);
    close(report.lambda, norm.total(), 1e-10);
    let corrected = encoding::corrected_one_body(&one, &two).unwrap();
    // Finite aliases/eigenvector gauges can change discontinuously at rounding
    // boundaries. Search the exact retained representation, while the separate
    // dense norm/tensor/full-Fock checks keep their independent 1e-10 gate.
    let allocated_vectors = if let Some(frame) = thc {
        let transported = frame.fit.transform(ctx, &frame.map(c)).unwrap();
        (0..factors.len())
            .map(|i| transported.reconstruct_factor(ctx, i).unwrap())
            .collect::<Vec<_>>()
    } else {
        vectors.clone()
    };
    let allocated_one = allocation_one.unwrap_or(&one);
    super::sparsity_oracle::verify(ctx, report, allocated_one, &allocated_vectors);
    let allocated_corrected =
        encoding::corrected_one_body_from_vectors_with_ctx(ctx, allocated_one, &allocated_vectors)
            .unwrap();
    super::allocation_oracle::verify(
        ctx,
        spec,
        report,
        allocated_one,
        &allocated_corrected,
        &allocated_vectors,
        (
            h.constant.as_hartree(),
            projection.map_or(0.0, |p| p.core_energy),
        ),
    );
    super::spectral_oracle::verify(
        ctx,
        report,
        (allocated_one, &allocated_vectors),
        (&one, &two),
        (
            h.constant.as_hartree(),
            projection.map_or(0.0, |p| p.core_energy),
        ),
    );
    let trace: f64 = (0..one.rows()).map(|i| corrected.get(i, i)).sum();
    let centering: f64 = -0.5
        * vectors
            .iter()
            .map(|w| (0..w.rows()).map(|i| w.get(i, i)).sum::<f64>().powi(2))
            .sum::<f64>();
    for row in &report.encodings {
        if super::allocation_oracle::selected(report, &row.encoding) {
            continue;
        }
        let (lambda, cost) = expected_cost(
            ctx,
            spec,
            row,
            c,
            &corrected,
            &vectors,
            thc,
            report.precision,
        );
        close(row.lambda_one_body, lambda.one_body, 1e-10);
        close(row.lambda_two_body, lambda.two_body, 1e-10);
        close(
            row.energy_offset.as_ref().unwrap().amplification,
            if row.encoding == "tensor-hypercontraction" {
                0.0
            } else {
                lambda.two_body
            },
            1e-10,
        );
        if row.uniform_preparation.is_none() {
            assert_eq!(row.toffolis, cost.toffolis);
            assert_eq!(row.logical_qubits, cost.logical_qubits);
        }
        check_offset(
            row,
            trace,
            centering,
            h.constant.as_hartree(),
            projection.map_or(0.0, |p| p.core_energy),
        );
        assert!(row.budget.as_ref().unwrap().total().0.is_nan());
    }
    assert!(!report.precision_is_dominant);
    assert!(report.budget.as_ref().unwrap().total().0.is_nan());
}

fn expected_cost(
    ctx: &Ctx,
    spec: &JobSpec,
    row: &qemicore_common::schema::result::EncodingInfo,
    c: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    thc: ThcMatrices<'_>,
    precision: f64,
) -> (encoding::EncodingLambda, encoding::Cost) {
    let bits = spec.task.encoding.as_ref().unwrap();
    let input = |lambda| Inputs {
        spin_orbitals: 2 * c.cols(),
        lambda,
        precision,
        coefficient_bits: bits.coefficient_bits.unwrap(),
    };
    match row.encoding.as_str() {
        "single-factorization" => {
            let value = encoding::lambda_single(corrected, vectors).unwrap();
            (
                value,
                encoding::SingleFactorization {
                    rank: vectors.len(),
                }
                .cost(&input(value.total()))
                .unwrap(),
            )
        }
        "double-factorization" => {
            let retained = encoding::DoubleFactorized::from_vectors(ctx, vectors, 0.0).unwrap();
            let value = encoding::lambda_double(ctx, corrected, retained.summary()).unwrap();
            let summary = retained.summary();
            assert_eq!(row.rank, summary.rank);
            (
                value,
                encoding::DoubleFactorization {
                    rank: summary.rank,
                    eigenvectors: summary.eigenvectors,
                    rotation_bits: bits.rotation_bits.unwrap(),
                }
                .cost(&input(value.total()))
                .unwrap(),
            )
        }
        "tensor-hypercontraction" => {
            let frame = thc.unwrap();
            let (x, z) = (frame.fit.leaves(), frame.fit.core());
            let value = thc_lambda(ctx, corrected, &frame.map(c), x, z);
            assert_eq!(row.rank, x.cols());
            assert!(row.thc_fit.is_none());
            (
                value,
                encoding::TensorHypercontraction {
                    rank: x.cols(),
                    rotation_bits: bits.rotation_bits.unwrap(),
                }
                .cost(&input(value.total()))
                .unwrap(),
            )
        }
        other => panic!("unexpected encoding {other}"),
    }
}

fn verify_frame(result: &CalcResult, overlap: &Matrix<f64>, c: &Matrix<f64>) {
    let report = result.resource.as_ref().unwrap();
    let frame = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .resource
        .as_ref()
        .unwrap();
    assert_eq!(report.orbitals, c.cols());
    assert_eq!(frame.source_orbitals, c.rows());
    let metric = congruence(overlap, c);
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            close(metric.get(i, j), if i == j { 1.0 } else { 0.0 }, 1e-10);
        }
    }
}

fn check_offset(
    row: &qemicore_common::schema::result::EncodingInfo,
    trace: f64,
    centering: f64,
    nuclear: f64,
    core: f64,
) {
    let offset = row.energy_offset.as_ref().unwrap();
    close(offset.one_body_trace, trace, 1e-10);
    close(offset.factor_centering, centering, 1e-10);
    close(offset.nuclear_repulsion, nuclear, 1e-10);
    close(offset.core_energy, core, 1e-10);
    close(
        offset.total,
        trace + centering + offset.amplification + nuclear + core,
        1e-10,
    );
}

fn thc_lambda(
    ctx: &Ctx,
    h: &Matrix<f64>,
    c: &Matrix<f64>,
    x: &Matrix<f64>,
    z: &Matrix<f64>,
) -> encoding::EncodingLambda {
    let mut norms = vec![0.0; x.cols()];
    for (mu, norm) in norms.iter_mut().enumerate() {
        for i in 0..c.cols() {
            let mut value = 0.0;
            for p in 0..c.rows() {
                value += c.get(p, i) * x.get(p, mu);
            }
            *norm += value * value;
        }
    }
    let mut two = 0.0;
    for mu in 0..x.cols() {
        for nu in 0..x.cols() {
            two += (z.get(mu, nu) * norms[mu] * norms[nu]).abs();
        }
    }
    encoding::EncodingLambda {
        one_body: eigh(ctx, h).unwrap().0.iter().map(|e| e.abs()).sum(),
        two_body: 0.5 * two,
    }
}
