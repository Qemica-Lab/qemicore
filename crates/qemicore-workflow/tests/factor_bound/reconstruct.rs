//! Independently assemble public native inputs, bypassing workflow factor helpers.
use super::{Ctx, TermKind, factorized, run, small, verify};
use qemicore_basis::BasisSet;
use qemicore_ints::{
    Derivative, IntegralEngine, OneElectronOperator, Screening, backend::native::MdEngine, cholesky,
};
use qemicore_resource::budget::active_subspace::determinants::{Sector, Space};
use qemicore_tensor::dense::Matrix;

pub(super) fn matrices(chol: &cholesky::Cholesky) -> Vec<Matrix<f64>> {
    (0..chol.rank)
        .map(|l| {
            let mut m = Matrix::square(chol.nbf);
            for p in 0..chol.nbf {
                for q in 0..chol.nbf {
                    m.set(
                        p,
                        q,
                        chol.vectors[l * chol.nbf * chol.nbf + p * chol.nbf + q],
                    );
                }
            }
            m
        })
        .collect()
}

pub(super) fn core_hamiltonian(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
) -> Matrix<f64> {
    let kinetic = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let nuclear = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .unwrap();
    kinetic.axpy(1., &nuclear).unwrap()
}

#[test]
fn independent_final_factor_and_prior_residual_reconstruction() {
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        for threshold in [1e-8, 0.05] {
            for fock in ["dense", "direct", "df"] {
                reconstruct(geometry, threshold, fock, false);
            }
        }
    }
}

pub(super) fn reconstruct(geometry: &str, threshold: f64, fock: &str, finite_df: bool) {
    reconstruct_with_uniform(geometry, threshold, fock, finite_df, false);
}

fn reconstruction_job(
    geometry: &str,
    threshold: f64,
    fock: &str,
    finite_df: bool,
    uniform: bool,
) -> super::JobSpec {
    let mut spec = small();
    spec.mol.geom = geometry.into();
    spec.engine.cholesky_threshold = Some(threshold);
    spec.engine.fock = Some(fock.into());
    if finite_df {
        spec.task.encoding = Some(
            serde_json::from_value(serde_json::json!({
                "coefficient_bits":8,"rotation_bits":8,"df_rotation_precision":true
            }))
            .unwrap(),
        );
    }
    if uniform {
        spec.task.encoding.as_mut().unwrap().uniform_preparation =
            Some(qemicore_common::schema::uniform_preparation::Spec {
                root_bits: 8,
                conditional_bits: 8,
            });
    }
    spec
}

pub(super) fn reconstruct_with_uniform(
    geometry: &str,
    threshold: f64,
    fock: &str,
    finite_df: bool,
    uniform: bool,
) {
    let ctx = Ctx::new();
    let spec = reconstruction_job(geometry, threshold, fock, finite_df, uniform);
    let result = run(&ctx, &spec);
    if uniform {
        super::uniform_binding::verify_uniform(&result);
    } else {
        verify(&result);
    }
    let r = result.resource.as_ref().unwrap();
    let b = r.active_space.as_ref().unwrap().bound.as_ref().unwrap();
    let mol = qemicore_mol::io::xyz::parse(geometry, 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let settings = qemicore_workflow::settings::resolve(&spec).unwrap().scf;
    let reference = qemicore_scf::rhf::run(&ctx, &mol, &basis, &MdEngine, settings).unwrap();
    let h = core_hamiltonian(&ctx, &mol, &basis);
    let ao_eri = MdEngine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let chol = if fock == "dense" {
        cholesky::decompose(&ctx, &ao_eri, basis.n_functions(), threshold).unwrap()
    } else {
        cholesky::decompose_direct(&ctx, &basis, threshold, Screening::default()).unwrap()
    };
    let factors = matrices(&chol);
    let source = factorized::Source {
        one_body: &h,
        factors: &factors,
        coefficients: &reference.coefficients,
    };
    let selection = Space {
        core: b.core.iter().fold(0, |mask, p| mask | (1 << p)),
        active: b.active.iter().fold(0, |mask, p| mask | (1 << p)),
    };
    let projected = factorized::project(&ctx, source, selection).unwrap();
    let compressed = cholesky::decompose_vectors(
        &ctx,
        &projected.factors,
        projected.one_body.rows(),
        threshold,
    )
    .unwrap();
    let actual = matrices(&compressed);
    let mut trial = vec![0.; b.selected_dimension];
    trial[0] = 1.;
    let evidence = factorized::run(
        &ctx,
        source,
        Sector {
            alpha: reference.n_occupied,
            beta: reference.n_occupied,
        },
        selection,
        &trial,
        factorized::Active {
            one_body: &projected.one_body,
            factors: &actual,
            scalar_ha: projected.core_energy,
        },
    )
    .unwrap();
    assert_eq!(evidence.minus_ha().to_bits(), b.minus_ha.to_bits());
    assert_eq!(evidence.plus_ha().to_bits(), b.plus_ha.to_bits());
    assert_eq!(
        evidence.active_scalar_ha().to_bits(),
        b.active_scalar_ha.to_bits()
    );
    let lambda =
        qemicore_resource::hamiltonian::lambda_from_vectors(&projected.one_body, &actual).unwrap();
    assert_eq!(lambda.total().to_bits(), r.lambda.to_bits());
    verify_sf_reference(
        &ctx,
        &projected.one_body,
        &actual,
        projected.core_energy,
        mol.nuclear_repulsion().unwrap(),
        &r.encodings[0],
    );
    verify_prior(&ctx, &ao_eri, &factors, &reference.coefficients, r);
    if finite_df {
        verify_df_reference(
            &ctx,
            &projected.one_body,
            &actual,
            projected.core_energy,
            mol.nuclear_repulsion().unwrap(),
            &r.encodings[1],
        );
    }
    if uniform {
        let corrected = qemicore_resource::encoding::corrected_one_body_from_vectors(
            &projected.one_body,
            &actual,
        )
        .unwrap();
        for row in &r.encodings {
            super::uniform_binding::verify_native(&ctx, &corrected, &actual, threshold, row);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn verify_df_reference(
    ctx: &Ctx,
    h: &Matrix<f64>,
    actual: &[Matrix<f64>],
    core: f64,
    nuclear: f64,
    row: &qemicore_common::schema::result::EncodingInfo,
) {
    let i = row.df_operator_bound.as_ref().unwrap();
    let corrected =
        qemicore_resource::encoding::corrected_one_body_from_vectors(h, actual).unwrap();
    let offset = row.energy_offset.as_ref().unwrap();
    // Reconstruct native point restoration from independently decomposed actual
    // final factors. This does not trust reported eigenvalues or scalar fields.
    let trace: f64 = (0..h.rows()).map(|p| corrected.get(p, p)).sum();
    let mut centering = 0.;
    let mut amplification = 0.;
    for w in actual {
        let values = qemicore_tensor::linalg::eigh(ctx, w).unwrap().0;
        let original_norm: f64 = values.iter().map(|v| v.abs()).sum();
        let kept: Vec<_> = values
            .into_iter()
            .filter(|v| original_norm * v.abs() > i.threshold_ha)
            .collect();
        let tr: f64 = kept.iter().sum();
        let norm: f64 = kept.iter().map(|v| v.abs()).sum();
        centering -= 0.5 * tr * tr;
        amplification += 0.25 * norm * norm;
    }
    let restored = trace + centering + amplification + nuclear + core;
    assert_eq!(
        [trace, centering, amplification, nuclear, core, restored].map(f64::to_bits),
        [
            offset.one_body_trace,
            offset.factor_centering,
            offset.amplification,
            offset.nuclear_repulsion,
            offset.core_energy,
            offset.total
        ]
        .map(f64::to_bits)
    );
    let evidence = factorized::df::run(
        ctx,
        factorized::Active {
            one_body: h,
            factors: actual,
            scalar_ha: core,
        },
        &corrected,
        restored,
        nuclear,
        factorized::df::Settings {
            coefficient_bits: i.coefficient_bits,
            rotation_bits: i.rotation_bits,
            threshold: i.threshold_ha,
        },
    )
    .unwrap();
    assert_eq!(
        [
            evidence.scalar_upper_ha(),
            evidence.one_body_upper_ha(),
            evidence.two_body_upper_ha(),
            evidence.operator_norm_upper_ha()
        ]
        .map(f64::to_bits),
        [
            i.scalar_upper_ha,
            i.one_body_upper_ha,
            i.two_body_upper_ha,
            i.operator_norm_upper_ha
        ]
        .map(f64::to_bits)
    );
}

fn verify_sf_reference(
    ctx: &Ctx,
    h: &Matrix<f64>,
    actual: &[Matrix<f64>],
    core: f64,
    nuclear: f64,
    row: &qemicore_common::schema::result::EncodingInfo,
) {
    let corrected =
        qemicore_resource::encoding::corrected_one_body_from_vectors(h, actual).unwrap();
    let sf = row.sf_operator_bound.as_ref().unwrap();
    let offset = row.energy_offset.as_ref().unwrap();
    verify_offset(&corrected, actual, core, nuclear, offset);
    let encoded = factorized::sf::run_with_common_scalar(
        ctx,
        factorized::Active {
            one_body: h,
            factors: actual,
            scalar_ha: core,
        },
        &corrected,
        offset.total,
        nuclear,
        row.coefficient_bits.unwrap(),
    )
    .unwrap();
    assert_eq!(
        [
            encoded.scalar_upper_ha(),
            encoded.one_body_upper_ha(),
            encoded.two_body_upper_ha(),
            encoded.operator_norm_upper_ha()
        ]
        .map(f64::to_bits),
        [
            sf.scalar_upper_ha,
            sf.one_body_upper_ha,
            sf.two_body_upper_ha,
            sf.operator_norm_upper_ha
        ]
        .map(f64::to_bits)
    );
}

fn verify_offset(
    corrected: &Matrix<f64>,
    factors: &[Matrix<f64>],
    core: f64,
    nuclear: f64,
    offset: &qemicore_common::schema::result::EncodingEnergyOffset,
) {
    // Reconstruct the actual *point* restoration in its declared evaluation
    // order, not an ideal exact-real recentering of the finite alias operator.
    let n = corrected.rows();
    let trace: f64 = (0..n).map(|p| corrected.get(p, p)).sum();
    let mut centering = 0.;
    let mut amplification = 0.;
    for w in factors {
        let tr: f64 = (0..n).map(|p| w.get(p, p)).sum();
        let norm: f64 = w.as_slice().iter().map(|v| v.abs()).sum();
        centering -= 0.5 * tr * tr;
        amplification += 0.25 * norm * norm;
    }
    assert_eq!(
        [
            trace,
            centering,
            amplification,
            nuclear,
            core,
            trace + centering + amplification + nuclear + core
        ]
        .map(f64::to_bits),
        [
            offset.one_body_trace,
            offset.factor_centering,
            offset.amplification,
            offset.nuclear_repulsion,
            offset.core_energy,
            offset.total
        ]
        .map(f64::to_bits),
    );
}

fn verify_prior(
    ctx: &Ctx,
    ao_eri: &[f64],
    factors: &[Matrix<f64>],
    coefficients: &Matrix<f64>,
    r: &qemicore_common::schema::result::ResourceInfo,
) {
    let b = r.active_space.as_ref().unwrap().bound.as_ref().unwrap();
    let prior = factorized::residual::run(ctx, ao_eri, factors, coefficients).unwrap();
    let term = r
        .budget
        .as_ref()
        .unwrap()
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Factorization)
        .unwrap();
    assert_eq!(
        prior.operator_norm_upper_ha().to_bits(),
        term.minus.to_bits()
    );
    assert_eq!(
        prior.operator_norm_upper_ha().to_bits(),
        term.plus.to_bits()
    );
    let declared = b
        .factor_input
        .as_ref()
        .unwrap()
        .source_residual
        .as_ref()
        .unwrap();
    assert_eq!(
        prior.maximum_residual_upper_ha().to_bits(),
        declared.maximum_residual_upper_ha.to_bits()
    );
    assert_eq!(
        prior.weighted_residual_upper_ha().to_bits(),
        declared.weighted_residual_upper_ha.to_bits()
    );
}
